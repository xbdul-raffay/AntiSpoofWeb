import os
import cv2
import numpy as np
import base64
import time
import threading
import torch
import torch.nn.functional as F

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name, get_kernel

from src.model_lib.MiniFASNet import (
    MiniFASNetV1,
    MiniFASNetV2,
    MiniFASNetV1SE,
    MiniFASNetV2SE
)

from src.data_io import transform as trans


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Silent Face Liveness API",
    version="1.0"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "resources",
    "anti_spoof_models"
)

INDEX_FILE = os.path.join(
    BASE_DIR,
    "templates",
    "index.html"
)


# ============================================================
# MODEL MAPPING
# ============================================================

MODEL_MAPPING = {
    "MiniFASNetV1": MiniFASNetV1,
    "MiniFASNetV2": MiniFASNetV2,
    "MiniFASNetV1SE": MiniFASNetV1SE,
    "MiniFASNetV2SE": MiniFASNetV2SE
}


# ============================================================
# STARTUP
# ============================================================

print("=" * 60)
print("SILENT FACE ANTI-SPOOFING")
print("=" * 60)

print("Loading models...")


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)


# ============================================================
# FACE DETECTOR
# ============================================================

predictor = AntiSpoofPredict(0)

cropper = CropImage()


# ============================================================
# FIND MODELS
# ============================================================

MODEL_PATHS = []

for filename in os.listdir(MODEL_DIR):

    if filename.lower().endswith(".pth"):

        MODEL_PATHS.append(
            os.path.join(
                MODEL_DIR,
                filename
            )
        )


if not MODEL_PATHS:

    raise RuntimeError(
        "No .pth models found in:\n"
        + MODEL_DIR
    )


print()
print("Models found:")

for path in MODEL_PATHS:

    print(
        "   ",
        os.path.basename(path)
    )


# ============================================================
# LOAD MODEL ONCE
# ============================================================

LOADED_MODELS = {}


def load_model(model_path):

    model_name = os.path.basename(
        model_path
    )

    print(
        "Loading:",
        model_name
    )

    # --------------------------------------------------------
    # Parse model name
    # --------------------------------------------------------

    h_input, w_input, model_type, scale = parse_model_name(
        model_name
    )

    if model_type not in MODEL_MAPPING:

        raise RuntimeError(
            f"Unknown model type: {model_type}"
        )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    kernel_size = get_kernel(
        h_input,
        w_input
    )

    model_class = MODEL_MAPPING[
        model_type
    ]

    model = model_class(
        conv6_kernel=kernel_size
    )

    model = model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    state_dict = torch.load(
        model_path,
        map_location=DEVICE
    )

    # Remove DataParallel "module." prefix
    new_state_dict = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith(
            "module."
        ):

            new_key = new_key[
                7:
            ]

        new_state_dict[
            new_key
        ] = value

    model.load_state_dict(
        new_state_dict
    )

    # --------------------------------------------------------
    # VERY IMPORTANT
    # --------------------------------------------------------

    model.eval()

    # Make sure gradients are disabled
    for parameter in model.parameters():

        parameter.requires_grad = False

    print(
        "   Model ready:",
        model_name
    )

    return {
        "model": model,
        "height": h_input,
        "width": w_input,
        "scale": scale
    }


# ============================================================
# PRELOAD
# ============================================================

print()
print("Preloading models...")

for model_path in MODEL_PATHS:

    model_name = os.path.basename(
        model_path
    )

    LOADED_MODELS[
        model_name
    ] = load_model(
        model_path
    )


print()
print("Models loaded!")

print(
    "Number of models:",
    len(LOADED_MODELS)
)

print()


# ============================================================
# LOCK
# ============================================================

MODEL_LOCK = threading.Lock()


# ============================================================
# REQUEST
# ============================================================

class LivenessRequest(BaseModel):

    image_base64: str


# ============================================================
# FACE DETECTION
# ============================================================

def detect_face(image):

    try:

        bbox = predictor.get_bbox(
            image
        )

        if bbox is None:
            return None

        if len(bbox) != 4:
            return None

        return bbox

    except Exception as e:

        print(
            "Face detection error:",
            e
        )

        return None


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_model(
    image,
    bbox,
    model_name
):

    model_data = LOADED_MODELS[
        model_name
    ]

    model = model_data[
        "model"
    ]

    h_input = model_data[
        "height"
    ]

    w_input = model_data[
        "width"
    ]

    scale = model_data[
        "scale"
    ]

    # --------------------------------------------------------
    # Crop face
    # --------------------------------------------------------

    params = {

        "org_img": image,

        "bbox": bbox,

        "scale": scale,

        "out_w": w_input,

        "out_h": h_input,

        "crop": True
    }

    if scale is None:

        params["crop"] = False

    face = cropper.crop(
        **params
    )

    if face is None:

        raise RuntimeError(
            "Face crop failed"
        )

    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------

    transform = trans.Compose([
        trans.ToTensor()
    ])

    tensor = transform(
        face
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        DEVICE
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    model.eval()

    with torch.inference_mode():

        output = model(
            tensor
        )

        probabilities = F.softmax(
            output,
            dim=1
        )

    return probabilities[
        0
    ].cpu().numpy()


# ============================================================
# LIVENESS
# ============================================================

def run_liveness(image):

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # FACE
    # --------------------------------------------------------

    bbox = detect_face(
        image
    )

    if bbox is None:

        return {
            "face_detected": False,
            "result": "NO FACE",
            "confidence": 0
        }

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    predictions = []

    # Only one inference at a time
    with MODEL_LOCK:

        for model_name in LOADED_MODELS:

            prediction = predict_model(
                image,
                bbox,
                model_name
            )

            predictions.append(
                prediction
            )

    # --------------------------------------------------------
    # ENSEMBLE
    # --------------------------------------------------------

    prediction_sum = np.sum(
        predictions,
        axis=0
    )

    prediction_average = (
        prediction_sum
        /
        len(predictions)
    )

    predicted_class = int(
        np.argmax(
            prediction_average
        )
    )

    confidence = float(
        prediction_average[
            predicted_class
        ]
    )

    # --------------------------------------------------------
    # SILENT FACE CLASS MAPPING
    # --------------------------------------------------------

    # Class 0 = fake
    # Class 1 = real
    # Class 2 = fake

    if predicted_class == 1:

        result = "LIVE"

    else:

        result = "SPOOF"

    # --------------------------------------------------------
    # TIME
    # --------------------------------------------------------

    inference_ms = (
        time.perf_counter()
        -
        start_time
    ) * 1000

    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    return {

        "face_detected": True,

        "result": result,

        "class": predicted_class,

        "confidence": round(
            confidence * 100,
            2
        ),

        "class_0": round(
            float(
                prediction_average[0]
            ) * 100,
            2
        ),

        "class_1": round(
            float(
                prediction_average[1]
            ) * 100,
            2
        ),

        "class_2": round(
            float(
                prediction_average[2]
            ) * 100,
            2
        ),

        "inference_ms": round(
            inference_ms,
            1
        ),

        "bbox": bbox
    }


# ============================================================
# API
# ============================================================

@app.post(
    "/api/liveness"
)
def liveness(
    request: LivenessRequest
):

    try:

        data = request.image_base64

        # ----------------------------------------------------
        # Remove Base64 header
        # ----------------------------------------------------

        if "," in data:

            data = data.split(
                ",",
                1
            )[1]

        # ----------------------------------------------------
        # Decode
        # ----------------------------------------------------

        image_bytes = base64.b64decode(
            data
        )

        np_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            raise HTTPException(
                status_code=400,
                detail="Invalid image"
            )

        # ----------------------------------------------------
        # LIVENESS
        # ----------------------------------------------------

        result = run_liveness(
            image
        )

        return result

    except HTTPException:

        raise

    except Exception as e:

        print(
            "ERROR:",
            str(e)
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# HEALTH
# ============================================================

@app.get(
    "/health"
)
def health():

    return {

        "status": "ok",

        "device": str(
            DEVICE
        ),

        "models": list(
            LOADED_MODELS.keys()
        )
    }


# ============================================================
# FRONTEND
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
def index():

    if not os.path.exists(
        INDEX_FILE
    ):

        return """
        <h1>index.html missing</h1>
        """

    with open(
        INDEX_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    import uvicorn

    print()
    print("=" * 60)
    print("SERVER STARTING")
    print("=" * 60)

    print(
        "Open Chrome:"
    )

    print(
        "http://127.0.0.1:8000"
    )

    print()

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1
    )