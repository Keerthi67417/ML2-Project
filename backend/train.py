import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from PIL import Image
from scipy import ndimage

def preprocess_vector(x: np.ndarray) -> np.ndarray:
    arr = x.reshape(28, 28).astype(np.float32)
    # MNIST already has white digit on black; scale to [0,1]
    arr = arr / 255.0

    # Threshold to find bounding box
    thresh = 0.1
    mask = arr > thresh
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.zeros((28 * 28,), dtype=np.float32)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = arr[y0:y1, x0:x1]

    # Resize longest side to 20, keep aspect
    h, w = cropped.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
        new_w = max(1, new_w)
    else:
        new_w = 20
        new_h = int(h * (20 / w))
        new_h = max(1, new_h)
    resized = np.array(Image.fromarray((cropped * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)) / 255.0

    # Pad to 28x28 centered
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # Center by center of mass
    cy, cx = ndimage.center_of_mass(canvas)
    if np.isnan(cy) or np.isnan(cx):
        return canvas.flatten()
    shift_y = int(round(14 - cy))
    shift_x = int(round(14 - cx))
    centered = ndimage.shift(canvas, shift=(shift_y, shift_x), mode='constant', cval=0.0)

    return centered.flatten().astype(np.float32)

def main():
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X = mnist.data.astype(np.float32)
    y = mnist.target

    # Preprocess all samples to match inference pipeline
    X_proc = np.vstack([preprocess_vector(x) for x in X])

    # Optionally subsample for faster training
    # idx = np.random.RandomState(42).choice(len(X_proc), size=30000, replace=False)
    # X_proc = X_proc[idx]; y = y[idx]

    X_train, X_test, y_train, y_test = train_test_split(X_proc, y, test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=3, weights='distance')
    model.fit(X_train, y_train)

    print('Accuracy:', model.score(X_test, y_test))
    joblib.dump(model, 'knn_model.joblib')

if __name__ == '__main__':
    main()