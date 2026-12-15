"""Pure image lookup. No transport, clock, image name or query pose accepted."""
import cv2
import numpy as np


from . import MIN_CONFIDENCE
NEIGHBOR_DEG = 18.
RIVAL_DEG = 35.
TEMP = 0.05


def describe(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 48):
        return None
    # Suppress the garment/floor/camera hood below the visual horizon.
    im = cv2.resize(image[:int(.78*len(image))], (80, 36), interpolation=cv2.INTER_AREA)
    color = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = color[:,:,0]
    if np.std(y) < 6:
        return None
    low = cv2.GaussianBlur(y,(0,0),3.2)
    mid = cv2.GaussianBlur(y,(0,0),.8) - low
    channels = [cv2.resize(low,(32,14)), cv2.resize(mid,(48,22)),
                cv2.resize(color[:,:,1:],(24,10))]
    weights = [0.5, 0.34, 0.16]
    parts = []
    for layer, weight in zip(channels,weights):
        x = layer - layer.mean(axis=(0,1), keepdims=True)
        parts.append(x.ravel()*(weight**.5 / max(np.linalg.norm(x), 1e-6)))
    vector = np.concatenate(parts)
    return vector / max(np.linalg.norm(vector), 1e-6)


class ViewBank:
    def __init__(self, frames):
        rows = []
        for img, angle in frames:
            descriptor = describe(img)
            if descriptor is not None and np.isfinite(angle):
                rows.append((descriptor,float(angle)))
        if not rows:
            raise ValueError("no usable reference views")
        descriptors, labels = zip(*rows)
        self.descriptors = np.stack(descriptors)
        self.labels = (np.asarray(labels)+180.)%360.-180.

    def recognize(self, image):
        result = dict(valid=False, estimate_deg=None,confidence=0.,reason="no_image_features")
        query=describe(image)
        if query is None:
            return result
        return self.match(query)

    def match(self, query):
        correlation = np.einsum("ij,j->i",self.descriptors,query)
        idx = int(np.argmax(correlation))
        peak = float(np.clip(correlation[idx],-1,1))
        delta = (self.labels-self.labels[idx]+180.)%360.-180.
        rival = correlation[np.abs(delta)>=RIVAL_DEG]
        margin = peak - float(np.max(rival)) if len(rival) else 0.
        valid = min(peak,margin/0.20) >= MIN_CONFIDENCE
        # Bounded ranking quality, not a calibrated probability.
        confidence = float(np.clip(min(peak,margin/0.20),0,1))
        estimate = None
        if valid:
            neighbors = np.abs(delta) <= NEIGHBOR_DEG
            w = np.exp((correlation[neighbors]-peak)/TEMP)
            estimate = float((self.labels[idx]+np.average(delta[neighbors],weights=w)+180)%360-180)
        return dict(valid=valid,estimate_deg=estimate, confidence=confidence,
                    reason="ok" if valid else ("poor_match" if peak<MIN_CONFIDENCE else "ambiguous"),
                    top_similarity=peak,margin=margin,anchor=idx)
