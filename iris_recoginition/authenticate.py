import os
import argparse
import scipy.io as sio
from multiprocessing import freeze_support
from utils.dl_extraction import IrisFeatureExtractor, compute_cosine_distance

dl_extractor = IrisFeatureExtractor('resnet50')
TEMPLATE_DIR = "templates/users"

def authenticate(user_id, image_path):
    template_path = os.path.join(TEMPLATE_DIR, f"{user_id}.mat")

    if not os.path.exists(template_path):
        return {"status": "User not registered", "score": None}

    print("[🔍] Extracting DL features...")
    probe_embedding = dl_extractor.extract_embedding(image_path)
    
    if probe_embedding is None:
        return {"status": "Feature Extraction Failed", "score": None}

    data = sio.loadmat(template_path)
    ref_embedding = data["embedding_vector"][0]

    score = compute_cosine_distance(probe_embedding, ref_embedding)

    print(f"[📏] Cosine Distance: {score:.4f}")

    threshold = 0.25
    if score < threshold:
        return {"status": "Authenticated", "score": score}
    else:
        return {"status": "Access Denied", "score": score}


if __name__ == "__main__":
    freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--user_id", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    result = authenticate(args.user_id, args.image)
    if result["status"] == "Authenticated":
        print("[✔] AUTHENTICATION SUCCESS")
    elif result["status"] == "Access Denied":
        print("[✘] AUTHENTICATION FAILED")
    else:
        print(f"[❌] {result['status']}")
