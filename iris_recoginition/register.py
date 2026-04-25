import os
import numpy as np
from scipy.io import savemat
from multiprocessing import freeze_support
from utils.dl_extraction import IrisFeatureExtractor
import torch.nn.functional as F
import torch

dl_extractor = IrisFeatureExtractor('resnet50')

def register_user(user_id, image_paths, template_dir="templates/users"):
    if len(image_paths) == 0:
        raise ValueError("❌ No image paths provided")

    embeddings = []

    for img in image_paths:
        if not os.path.exists(img):
            print(f"[⚠] File not found: {img}")
            continue

        print(f"[INFO] Processing {img}")
        embedding = dl_extractor.extract_embedding(img)
        if embedding is not None:
            embeddings.append(embedding)

    if len(embeddings) == 0:
        raise RuntimeError("❌ No valid images processed")

    # 🔐 Average embedding fusion
    stacked_embeddings = np.stack(embeddings, axis=0)
    mean_embedding = np.mean(stacked_embeddings, axis=0)
    
    # L2-normalize
    fused_embedding_tensor = torch.from_numpy(mean_embedding).float()
    normalized_fused_embedding = F.normalize(fused_embedding_tensor, p=2, dim=0)
    final_embedding = normalized_fused_embedding.numpy()

    os.makedirs(template_dir, exist_ok=True)
    save_path = os.path.join(template_dir, f"{user_id}.mat")

    savemat(save_path, {
        "embedding_vector": final_embedding
    })

    print(f"[✔] USER {user_id} REGISTERED using {len(embeddings)} images")


# =====================
# ENTRY POINT
# =====================
if __name__ == "__main__":
    freeze_support()

    # 🔽 EXAMPLE: 2 users × 5 images each
    users = {
        "aditya": [
            "../CASIA1/9/009_1_1.jpg",
            "../CASIA1/9/009_1_2.jpg",
            "../CASIA1/9/009_1_3.jpg",
            "../CASIA1/9/009_2_1.jpg",
            "../CASIA1/9/009_2_3.jpg",
        ]
    }

    for uid, paths in users.items():
        register_user(uid, paths)
