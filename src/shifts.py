# Simple image changes for the robustness tests
# - all take and return a BGR uint8 image
import numpy as np
import cv2


def mirror(img):
    return cv2.flip(img, 1)


def shift(img, px=8):
    h, w = img.shape[:2]
    m = np.float32([[1, 0, px], [0, 1, px]])
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def rotate(img, deg=10):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def noise(img, std, seed=0):
    ran = np.random.default_rng(seed)
    out = img.astype(np.float32) + ran.normal(0, std, img.shape)
    return out.clip(0, 255).astype(np.uint8)


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def lowres(img, size):
    h, w = img.shape[:2]
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def brightness(img, f):
    return (img.astype(np.float32) * f).clip(0, 255).astype(np.uint8)


def contrast(img, f):
    x = img.astype(np.float32)
    return ((x - x.mean()) * f + x.mean()).clip(0, 255).astype(np.uint8)


def gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def box(img, y0, y1, x0, x1, colour):
    # - cover part of the face
    # - coordinates are fractions of the image size
    out = img.copy()
    h, w = img.shape[:2]
    out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = colour
    return out
