from PIL import Image, ImageOps
import numpy as np

def preprocess_image(img) -> np.ndarray:
    if isinstance(img, str):
        img = Image.open(img)

    # niveaux de gris
    img = img.convert("L")

    # inversion : chiffre blanc sur fond noir
    img = ImageOps.invert(img)

    # numpy
    arr = np.array(img)

    # recuperer la zone utile du chiffre
    coords = np.argwhere(arr > 20)
    if coords.size == 0:
        arr = np.zeros((28, 28), dtype=np.float32)
        return arr.reshape(1, 28, 28, 1)
    
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    # crop du chiffre
    arr = arr[y0:y1, x0:x1]
    img = Image.fromarray (arr)

    # redimensionner en gardant les proportions
    img.thumbnail ((20, 20), Image.Resampling.LANCZOS)

    # creer canvas 28x28 noir
    new_img = Image.new("L", (28, 28), 0)

    # centrer le chiffre
    x =(28 - img.width) // 2
    y =(28 - img.height) // 2
    new_img.paste(img, (x, y))

    arr = np.array(new_img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)

    return arr