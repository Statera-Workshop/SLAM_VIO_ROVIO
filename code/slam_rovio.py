"""
ROVIO - robust visual-inertial odometry with a direct EKF (Bloesch, Omari, Hutter, Siegwart, IROS 2015; IJRR 2017).

No key-point matching and no optimisation window: the brightness values of small patches are the measurement of a Kalman filter.
  1. ROBOCENTRIC state: every landmark is stored in the CAMERA frame as bearing vector + inverse distance. A new landmark starts with
     a precise bearing and an almost unknown distance; no delayed initialisation is needed.
  2. Prediction: gyroscope and accelerometer move the camera, so all bearings and distances move the other way.
  3. Update: a patch taken at the first sight is compared with the image at the predicted place. Residual = brightness difference,
     Jacobian = image gradient x projection. The update is ITERATED, because the image is not linear.
  4. A QR decomposition turns the 128 brightness values of a patch into a 2-number residual.
Simplifications: camera and IMU share one frame, patches are not warped but are taken anew when the view has changed.
Error state: p, v (camera frame), phi (rotation), ba, bw, then for every landmark 2 numbers for the bearing and 1 for the inverse distance.
"""
import cv2
import numpy as np
from slam_core import Room, bilinear, camera, exp_so3, hat, log_so3, orthonormal, pyramid

GRAV = np.array([0, 0, -9.81])
MAXF, H = 22, 4                                              # number of landmarks, half patch size
FPS, SUB = 20, 10                                            # images per second, IMU samples per image


def basis(m):
    """Two unit vectors orthogonal to the bearing m."""
    a = np.cross(m, [0, 1, 0] if abs(m[1]) < .8 else [1, 0, 0])
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(m, a)], 1)


def path(t):
    """Smooth motion in front of a wall and its rotation (camera axes)."""
    p = np.array([-.9 + .4 * np.sin(.9 * t), 1.1 * np.sin(.7 * t), 1.45 + .35 * np.sin(1.1 * t)])
    yaw, pitch, roll = .15 * np.sin(.5 * t), .08 * np.sin(.8 * t), .06 * np.sin(.6 * t)
    C = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])
    return exp_so3([0, 0, yaw]) @ exp_so3([0, pitch, 0]) @ exp_so3([roll, 0, 0]) @ C, p


def patch_at(pyr, u, K):
    """Patches of 8 x 8 pixels on pyramid levels 1 and 2 with gradients with respect to a level-0 pixel."""
    g = np.arange(-H, H) + .5
    a, b = np.meshgrid(g, g)
    val, grad = [], []
    for l in (1, 2):
        s = 2. ** l
        x, y = (u[0] + .5) / s - .5 + a, (u[1] + .5) / s - .5 + b
        im = pyr[l]
        val.append(bilinear(im, x, y).ravel())
        gx = (bilinear(im, x + .5, y) - bilinear(im, x - .5, y)).ravel() / s
        gy = (bilinear(im, x, y + .5) - bilinear(im, x, y - .5)).ravel() / s
        grad.append(np.stack([gx, gy], 1))
    return np.concatenate(val), np.concatenate(grad)


class Rovio:
    def __init__(s, K, R, p, v, rng):
        s.K, s.R, s.p, s.v, s.ba, s.bw = K, R, p, v, np.zeros(3), np.zeros(3)
        s.m, s.rho, s.tpl, s.age, s.anchor = [], [], [], [], []
        s.P = np.diag(np.r_[[1e-8] * 3, [1e-3] * 3, [1e-5] * 3, [4e-3] * 3, [1e-4] * 3])

    def predict(s, w, a, dt):
        """Step 2 for one IMU sample. Feature position in the camera frame c = m / rho moves with c' = dR^T (c - v dt)."""
        w, a = w - s.bw, a - s.ba
        dR, n = exp_so3(w * dt), 15 + 3 * len(s.m)
        A, N = np.eye(n), np.zeros((n, 6))                   # N: influence of accelerometer and gyroscope noise
        gb = s.R.T @ GRAV
        A[0:3, 3:6], A[0:3, 6:9] = s.R * dt, -s.R @ hat(s.v) * dt
        A[3:6, 3:6], A[3:6, 6:9], A[3:6, 9:12] = dR.T, dR.T @ hat(gb) * dt, -dR.T * dt
        nv = dR.T @ (s.v + (a + gb) * dt)
        A[3:6, 12:15] = -hat(nv) * dt
        A[6:9, 6:9], A[6:9, 12:15] = dR.T, -np.eye(3) * dt
        N[3:6, :3], N[3:6, 3:], N[6:9, 3:] = -dR.T * dt, -hat(nv) * dt, -np.eye(3) * dt
        for i, (m, q) in enumerate(zip(s.m, s.rho)):
            c = m - q * s.v * dt                             # scaled by rho: well defined for far points, too
            e = dR.T @ c
            L = np.linalg.norm(e)
            m2, B1, B2, k = e / L, basis(m), basis(e / L), 15 + 3 * i
            T = B2.T / L                                     # d(bearing error) / d(e)
            A[k:k + 2, k:k + 2] = T @ dR.T @ B1
            A[k:k + 2, k + 2] = -T @ dR.T @ s.v * dt
            A[k:k + 2, 3:6] = -T @ dR.T * q * dt
            A[k:k + 2, 12:15] = -T @ hat(e) * dt
            A[k + 2, k:k + 2] = -q / L ** 2 * (m2 @ dR.T @ B1)
            A[k + 2, k + 2] = 1 / L + q / L ** 2 * (m2 @ dR.T @ s.v) * dt
            A[k + 2, 3:6] = q ** 2 / L ** 2 * (m2 @ dR.T) * dt
            N[k:k + 2, 3:] = -T @ hat(e) * dt
            s.m[i], s.rho[i] = m2, q / L
        s.p, s.v, s.R = s.p + s.R @ s.v * dt, nv, s.R @ dR
        s.P = A @ s.P @ A.T + N @ np.diag([.03 ** 2 / dt] * 3 + [.003 ** 2 / dt] * 3) @ N.T
        s.P[range(9, 12), range(9, 12)] += 1e-7 * dt
        s.P[range(12, 15), range(12, 15)] += 1e-8 * dt
        j = np.arange(15, n, 3)
        s.P[j, j] += 1e-7 * dt
        s.P[j + 1, j + 1] += 1e-7 * dt

    def pixel(s, m):
        return np.array([s.K[0, 0] * m[0] / m[2] + s.K[0, 2], s.K[1, 1] * m[1] / m[2] + s.K[1, 2]])

    def shift(s, d):
        s.p, s.v, s.R = s.p + d[:3], s.v + d[3:6], s.R @ exp_so3(d[6:9])
        s.ba, s.bw = s.ba + d[9:12], s.bw + d[12:15]
        for i in range(len(s.m)):
            m = s.m[i] + basis(s.m[i]) @ d[15 + 3 * i:17 + 3 * i]
            s.m[i] = m / np.linalg.norm(m)
            s.rho[i] = max(s.rho[i] + d[17 + 3 * i], .02)

    def update(s, pyr, wh):
        """Steps 3 and 4: one iterated update per landmark. Returns the landmarks that failed."""
        bad = []
        for i in range(len(s.m)):
            k, n = 15 + 3 * i, len(s.P)
            m0, B = s.m[i].copy(), basis(s.m[i])
            if m0[2] < .2 or not (20 < s.pixel(m0)[0] < wh[0] - 20 and 20 < s.pixel(m0)[1] < wh[1] - 20):
                bad.append(i)
                continue
            C = s.P[k:k + 2, k:k + 2]
            best = None
            w, V = np.linalg.eigh(C)
            grid = [np.zeros(2)] + [V @ (np.sqrt(w) * np.array(g)) for g in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))] if w[1] > (2 / s.K[0, 0]) ** 2 else [np.zeros(2)]
            for d0 in grid:                                  # several starts when the predicted place is uncertain
                d = d0.copy()                                # shift of the bearing in its tangent plane
                for _ in range(8):
                    m = m0 + B @ d
                    val, grad = patch_at(pyr, s.pixel(m), s.K)
                    if not np.isfinite(val).all():
                        break
                    q = val - s.tpl[i]
                    q = q - q.mean()                         # a change of illumination does not matter
                    f = s.K[0, 0]
                    dpi = np.array([[f / m[2], 0, -f * m[0] / m[2] ** 2], [0, f / m[2], -f * m[1] / m[2] ** 2]])
                    J = grad @ dpi @ B
                    J = J - J.mean(0)
                    Q, Rr = np.linalg.qr(J)                  # step 4: 128 numbers -> 2 numbers
                    y, r2 = Q.T @ q, .02 ** 2
                    S = Rr @ C @ Rr.T + r2 * np.eye(2)
                    new = C @ Rr.T @ np.linalg.solve(S, -(y - Rr @ d))
                    step, d = np.linalg.norm(new - d), new
                    if step < 2e-5:
                        break
                e = np.sqrt(np.mean(q ** 2)) if np.isfinite(val).all() else 9
                if best is None or e < best[0]:
                    best = (e, d, Rr)
            e, d, Rr = best
            maha = d @ np.linalg.solve(C + 1e-12 * np.eye(2), d)
            if e > .07 or maha > 16:
                bad.append(i)
                continue
            # the 2-number residual says that the bearing should move by d: ordinary Kalman update of the whole state
            Hk = np.zeros((2, n))
            Hk[:, k:k + 2] = Rr
            W = Rr @ C @ Rr.T + .02 ** 2 * np.eye(2)
            Kg = np.linalg.solve(W, Hk @ s.P).T
            y = Rr @ np.linalg.solve(C @ Rr.T @ np.linalg.inv(W) @ Rr + 1e-12 * np.eye(2), d)
            s.shift(Kg @ y)
            I = np.eye(n) - Kg @ Hk
            s.P = I @ s.P @ I.T + .02 ** 2 * Kg @ Kg.T
        return bad

    def remove(s, idx):
        for i in sorted(idx, reverse=True):
            o = np.setdiff1d(np.arange(len(s.P)), np.arange(15 + 3 * i, 18 + 3 * i))
            s.P = s.P[np.ix_(o, o)]
            for a in (s.m, s.rho, s.tpl, s.age, s.anchor):
                del a[i]

    def add(s, im, pyr, wh):
        """New landmarks at strong corners far from the present ones (step 1)."""
        if len(s.m) >= MAXF - 4:
            return
        mask = np.zeros(im.shape, np.uint8)
        mask[28:-28, 28:-28] = 255
        for m in s.m:
            cv2.circle(mask, tuple(int(a) for a in s.pixel(m)), 24, 0, -1)
        c = cv2.goodFeaturesToTrack((im * 255).astype(np.uint8), MAXF - len(s.m), .02, 24, mask=mask, blockSize=7)
        for u in (c[:, 0] if c is not None else []):
            m = np.array([(u[0] - s.K[0, 2]) / s.K[0, 0], (u[1] - s.K[1, 2]) / s.K[1, 1], 1.])
            s.m.append(m / np.linalg.norm(m))
            q = np.median(s.rho) if len(s.rho) > 5 else .3
            s.rho.append(q)
            s.tpl.append(patch_at(pyr, s.pixel(m), s.K)[0])
            s.age.append(0)
            s.anchor.append((s.R.copy(), s.p.copy()))
            n = len(s.P)
            P = np.zeros((n + 3, n + 3))
            P[:n, :n] = s.P
            P[n, n] = P[n + 1, n + 1] = (.3 / s.K[0, 0]) ** 2
            P[n + 2, n + 2] = .2 ** 2
            s.P = P


def run(seed):
    rng = np.random.RandomState(seed)
    room, (K, wh) = Room(seed), camera(240., (320, 240))
    dt, n = 1 / (FPS * SUB), 16 * FPS
    eps = 1e-3
    v0 = (path(eps)[1] - path(-eps)[1]) / (2 * eps)
    R0, p0 = path(0)
    f = Rovio(K, R0 @ exp_so3(rng.normal(0, .003, 3)), p0.copy(), R0.T @ v0 + rng.normal(0, .02, 3), rng)
    bw, ba = rng.normal(0, .008, 3), rng.normal(0, .05, 3)
    Rd, pd, vd = f.R.copy(), f.p.copy(), R0 @ f.v
    est, gt, dead, lost, seen = [], [], [], 0, 0
    for k in range(n):
        if k:
            for j in range(SUB):
                t = ((k - 1) * SUB + j + .5) * dt
                Ra, Rb = path(t - dt / 2)[0], path(t + dt / 2)[0]
                acc = (path(t + 2e-3)[1] - 2 * path(t)[1] + path(t - 2e-3)[1]) / 4e-6
                w = log_so3(Ra.T @ Rb) / dt + bw + rng.normal(0, .003 / np.sqrt(dt) * .5, 3)
                a = Ra.T @ (acc - GRAV) + ba + rng.normal(0, .03 / np.sqrt(dt) * .5, 3)
                f.predict(w, a, dt)
                aw = Rd @ a + GRAV
                pd, vd, Rd = pd + vd * dt + aw * dt * dt / 2, vd + aw * dt, Rd @ exp_so3(w * dt)
            f.R = orthonormal(f.R)
        Rt, pt = path(k * SUB * dt)
        im, _ = room.render(Rt, pt, K, wh, .01, rng)
        pyr = pyramid(im, 3)
        bad = f.update(pyr, wh)
        lost += len(bad)
        seen += len(f.m)
        f.remove(bad)
        for i in range(len(f.m)):                            # take the patch anew when the view has changed a lot
            f.age[i] += 1
            if np.linalg.norm(f.anchor[i][1] - f.p) * f.rho[i] > .15 or np.linalg.norm(log_so3(f.anchor[i][0].T @ f.R)) > .12:
                val = patch_at(pyr, f.pixel(f.m[i]), K)[0]
                if np.isfinite(val).all():
                    f.tpl[i], f.anchor[i] = val, (f.R.copy(), f.p.copy())
                    j = 15 + 3 * i
                    f.P[j, j] += (.1 / K[0, 0]) ** 2
                    f.P[j + 1, j + 1] += (.1 / K[0, 0]) ** 2
        f.add(im, pyr, wh)
        est.append(f.p.copy())
        gt.append(pt)
        dead.append(pd.copy())
    return est, gt, dict(imu_only=dead, landmark_updates=seen, updates_rejected=lost, gyro_bias_error=float(np.linalg.norm(f.bw - bw)), acc_bias_error=float(np.linalg.norm(f.ba - ba)))
