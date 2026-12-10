import cv2
import numpy as np

SIZE = 256


def to_gray(img):
    return cv2.cvtColor(cv2.resize(img, (SIZE, SIZE)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def log_spectrum(gray):
    """Centered 2D FFT magnitude on a log scale. Generators often leave periodic traces here."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))


def radial_profile(spec, bins=32):
    """Average the spectrum in rings around the center -> a 1D curve."""
    h, w = spec.shape
    y, x = np.indices((h, w))
    r = np.hypot(x - w // 2, y - h // 2)
    idx = np.minimum((r / r.max() * bins).astype(int), bins - 1).ravel()
    sums = np.bincount(idx, weights=spec.ravel(), minlength=bins)
    return sums / np.maximum(np.bincount(idx, minlength=bins), 1)


def noise_stats(gray):
    """What is left after removing the smooth image: std, mean abs, kurtosis."""
    resid = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    kurt = ((resid - resid.mean()) ** 4).mean() / (resid.var() ** 2 + 1e-8)
    return [resid.std(), np.abs(resid).mean(), kurt]


def ela_stats(img, quality=90):
    """Error level analysis: re-save as JPEG and see how much the pixels change."""
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    diff = cv2.absdiff(img, cv2.imdecode(buf, 1)).astype(np.float32)
    return [diff.mean(), diff.std()]


def extract(img):
    gray = to_gray(img)
    feats = list(radial_profile(log_spectrum(gray))) + noise_stats(gray) + ela_stats(cv2.resize(img, (SIZE, SIZE)))
    return np.array(feats, np.float32)  # 32 + 3 + 2 = 37 values
