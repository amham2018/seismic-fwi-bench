"""Compare waveform inversion and learned velocity regression on held-out acoustic models."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import minimize
from acoustic import Survey


def run(seed, iterations, output):
    rng = np.random.default_rng(seed)
    low = Survey(nt=360, frequency=8)
    high = Survey(nt=360, frequency=16)
    z, x = np.indices(low.shape)
    basis = np.stack([np.exp(-.5*((z-cz)/sz)**2-.5*((x-cx)/sx)**2)
                      for cz,cx,sz,sx in [(20,18,5,8),(23,36,6,9),(20,54,5,8),
                                          (33,25,5,8),(33,47,5,8)]])
    bound = .13
    background = 2000 + 4*z

    def model(weights):
        return background * np.sqrt(1+np.einsum('i,ijk->jk', weights,basis))

    def forward(survey, weights):
        return np.stack([survey.forward(model(weights),source=shot)[0] for shot in survey.shots])

    def feature(records):
        return np.concatenate([records[survey][:,::8,::2].ravel() for survey in (low,high)])

    def simulate_feature(weights):
        return feature({survey:forward(survey,weights) for survey in (low,high)})

    train = rng.uniform(-bound,bound,size=(32,len(basis)))
    start = perf_counter()
    clean = simulate_feature(np.zeros(len(basis)))
    vectors = np.stack([simulate_feature(weights)-clean for weights in train])
    train_seconds = perf_counter()-start
    kernel = vectors@vectors.T
    dual = np.linalg.solve(kernel+np.eye(len(train))*.001*np.trace(kernel)/len(train),train)
    scores = []
    examples = []
    for target in rng.uniform(-bound,bound,size=(2,len(basis))):
        records = {survey:forward(survey,target) for survey in (low,high)}
        start = perf_counter()
        learned = np.clip((feature(records)-clean)@vectors.T@dual,-bound,bound)
        learned_seconds = perf_counter()-start
        def invert(stages):
            initial = np.zeros(len(basis))
            start = perf_counter()
            for survey in stages:
                data = records[survey]
                norm = np.sum(data**2)
                scale = survey.dt**2 * background**2

                def evaluate(weights):
                    speed = model(weights)
                    cost = 0.
                    gradient = np.zeros(survey.shape)
                    for shot, observed in zip(survey.shots,data):
                        predicted, acceleration = survey.forward(speed,source=shot,save=True)
                        residual = predicted-observed
                        cost += np.sum(residual**2)
                        gradient += survey.transpose(speed,residual,acceleration,scale)
                    return .5*cost/norm, np.einsum('ijk,jk->i',basis,gradient)/norm

                initial = minimize(evaluate,initial,jac=True,method="L-BFGS-B",
                                   bounds=[(-bound,bound)]*len(basis),
                                   options={"maxiter":iterations,"gtol":1e-9}).x
            return initial, perf_counter()-start

        multiscale, fwi_seconds = invert((low,high))
        high_only, high_seconds = invert((high,))
        truth = model(target)
        rows = {}
        for name,weights,seconds in [("initial",np.zeros(len(basis)),0.),("learned",learned,learned_seconds),
                                     ("fwi",multiscale,fwi_seconds),("fwi_high_only",high_only,high_seconds)]:
            predicted = model(weights)
            residual = forward(high,weights)-records[high]
            rows[name] = {"velocity_rmse_mps":float(np.sqrt(np.mean((predicted-truth)**2))),
                          "relative_high_band_residual":float(np.linalg.norm(residual)/np.linalg.norm(records[high])),
                          "runtime_s":seconds}
        scores.append(rows)
        examples.append((truth,model(learned),model(multiscale),model(high_only)))

    output.mkdir(parents=True,exist_ok=True)
    summary = {"seed":seed,"training_records":len(train),"train_seconds":train_seconds,"held_out":scores}
    (output/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    fig, axes = plt.subplots(len(examples),4,figsize=(13,5.5),layout="constrained")
    for row, group in zip(axes,examples):
        for ax, field, title in zip(row,group,["Held-out model","Learned ridge baseline","Multiscale FWI","High-band-only FWI"]):
            image=ax.imshow(field,vmin=1850,vmax=2320,cmap="viridis")
            ax.set(title=title,xlabel="Lateral sample",ylabel="Depth sample")
    fig.colorbar(image,ax=axes,label="Acoustic velocity (m/s)")
    fig.savefig(output/"comparison.png",dpi=150)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=19)
    parser.add_argument("--iterations",type=int,default=8,choices=range(1,51),metavar="1–50")
    parser.add_argument("--output",type=Path,default=Path("results"))
    args = parser.parse_args()
    run(args.seed,args.iterations,args.output)
