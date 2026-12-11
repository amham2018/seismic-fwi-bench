"""Small 2D second-order acoustic propagator and its discrete transpose."""
import numpy as np


def lap(field, dx):
    result = -4 * field.copy()
    result[1:] += field[:-1]
    result[:-1] += field[1:]
    result[:, 1:] += field[:, :-1]
    result[:, :-1] += field[:, 1:]
    return result / dx**2


class Survey:
    def __init__(self, shape=(48, 72), dx=15., dt=.002, nt=350, frequency=15.):
        self.shape, self.dx, self.dt, self.nt = shape, dx, dt, nt
        self.shots = np.linspace(10, shape[1]-11, 5, dtype=int)
        self.receivers = (7, np.arange(7, shape[1]-7, 2))
        z, x = np.indices(shape)
        edge = np.minimum.reduce([z, shape[0]-1-z, x, shape[1]-1-x])
        self.damp = np.exp(-.20 * (np.maximum(0, 8-edge)/8)**2)
        time = np.arange(nt)*dt
        square = (np.pi*frequency*(time-1.5/frequency))**2
        self.wavelet = (1-2*square)*np.exp(-square)

    def forward(self, speed, source=None, forcing=None, save=False):
        coefficient = self.dt**2 * speed**2
        if np.max(speed)*self.dt/self.dx >= 1/np.sqrt(2):
            raise ValueError("Acoustic CFL limit exceeded")
        prev = np.zeros(self.shape)
        now = prev.copy()
        traces = np.zeros((self.nt, len(self.receivers[1])))
        history = np.empty((self.nt, *self.shape)) if save else None
        for k in range(self.nt):
            acceleration = lap(now, self.dx)
            if save:
                history[k] = acceleration
            step = 2*now-prev+coefficient*acceleration
            if source is not None:
                step[7, source] += self.wavelet[k]
            if forcing is not None:
                step += forcing[k]
            step *= self.damp
            traces[k] = step[self.receivers]
            prev, now = now, step
        return traces, history

    def transpose(self, speed, traces, acceleration, scale):
        coefficient = self.dt**2 * speed**2
        sensitivity = np.zeros(self.shape)
        future = np.zeros(self.shape)
        second = future.copy()
        for k in range(self.nt-1, -1, -1):
            future[self.receivers] += traces[k]
            weighted = self.damp * future
            sensitivity += weighted * acceleration[k] * scale
            future, second = second+2*weighted+lap(coefficient*weighted,self.dx), -weighted
        return sensitivity
