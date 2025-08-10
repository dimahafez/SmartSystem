import os
# Workaround for OpenMP runtime conflicts on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import shutil
from collections import defaultdict
import random
import pickle

import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import faiss
from facenet_pytorch import InceptionResnetV1

def organize(source_dir, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
    for item in os.listdir(source_dir):
        item_path = os.path.join(source_dir, item)
        if os.path.isdir(item_path):
            file_count = sum(
                1 for entry in os.listdir(item_path)
                if os.path.isfile(os.path.join(item_path, entry))
            )
            if file_count >= 3:
                dest_path = os.path.join(dest_dir, item)
                try:
                    shutil.copytree(item_path, dest_path)
                    print(f"Copied directory: {item} (contains {file_count} files)")
                except Exception as e:
                    print(f"Error copying {item}: {e}")

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess_image(image_path_or_pil):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    if not isinstance(image_path_or_pil, Image.Image):
        image = Image.open(image_path_or_pil).convert('RGB')
    else:
        image = image_path_or_pil
    tensor = transform(image).unsqueeze(0)
    return tensor

def load_dataset(dataset_path, test_size=1, seed=247):
    random.seed(seed)
    train_images = defaultdict(list)
    test_images = defaultdict(list)
    errors = []
    if not os.path.isdir(dataset_path):
        raise ValueError(f"Dataset path '{dataset_path}' does not exist or is not a directory.")
    person_dirs = [d for d in os.listdir(dataset_path)
                   if os.path.isdir(os.path.join(dataset_path, d))]
    for person in tqdm(person_dirs, desc="Loading dataset"):
        folder = os.path.join(dataset_path, person)
        image_files = [f for f in os.listdir(folder)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            continue
        random.shuffle(image_files)
        test_samples = image_files[:test_size]
        for img_name in image_files:
            img_path = os.path.join(folder, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                if img_name in test_samples:
                    test_images[person].append(img)
                else:
                    train_images[person].append(img)
            except Exception:
                errors.append(person)
    return train_images, test_images, errors

def process_database(images_by_person, model, device):
    # Optionally limit faiss threads to avoid OpenMP conflicts
    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    embeddings = []
    ids = []
    for person_id, imgs in tqdm(images_by_person.items(), desc="Processing people"):
        person_embs = []
        for img in imgs:
            with torch.no_grad():
                tensor = preprocess_image(img).to(device)
                emb = model(tensor)
                emb = emb.squeeze().cpu().numpy()
            person_embs.append(emb)
        if person_embs:
            avg_emb = np.mean(person_embs, axis=0)
            embeddings.append(avg_emb)
            ids.append(person_id)
    if not embeddings:
        raise ValueError("No embeddings generated. Check the dataset.")
    emb_array = np.array(embeddings, dtype='float32')
    dim = emb_array.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(emb_array)
    return index, ids

def save_database(index, ids, index_path='face_index.faiss', ids_path='face_ids.pkl'):
    faiss.write_index(index, index_path)
    with open(ids_path, 'wb') as f:
        pickle.dump(ids, f)
    print(f"Database saved: index -> {index_path}, ids -> {ids_path}")

def load_database(index_path='face_index.faiss', ids_path='face_ids.pkl'):
    if not os.path.exists(index_path) or not os.path.exists(ids_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(ids_path, 'rb') as f:
        ids = pickle.load(f)
    print(f"Database loaded: index <- {index_path}, ids <- {ids_path}")
    return index, ids

def register_person(person_id, image_paths, model, device, index=None, ids=None):
    emb_list = []
    for img in image_paths:
        with torch.no_grad():
            tensor = preprocess_image(img).to(device)
            emb = model(tensor).squeeze().cpu().numpy()
        emb_list.append(emb)
    if not emb_list:
        raise ValueError("No images provided for registration.")
    avg_emb = np.mean(emb_list, axis=0).astype('float32')
    if index is None or ids is None:
        dim = avg_emb.shape[0]
        index = faiss.IndexFlatL2(dim)
        ids = []
    index.add(np.expand_dims(avg_emb, axis=0))
    ids.append(person_id)
    print(f"Registered person '{person_id}' with {len(image_paths)} images.")
    return index, ids

def search_person(query_image, index, ids, model, device, k=5):
    if index is None or ids is None:
        raise ValueError("Index or ids not initialized.")
    with torch.no_grad():
        tensor = preprocess_image(query_image).to(device)
        emb = model(tensor).squeeze().cpu().numpy()
    distances, indices = index.search(emb.reshape(1, -1), k)
    return [(ids[i], float(dist)) for i, dist in zip(indices[0], distances[0])]

def evaluate_search(test_images, index, ids, model, device):
    if index is None or ids is None:
        raise ValueError("Index or ids not initialized.")
    correct_hard = 0
    total = 0
    for person_id, imgs in tqdm(test_images.items(), desc="Evaluating hard"):
        for img in imgs:
            results = search_person(img, index, ids, model, device, k=1)
            if results and results[0][0] == person_id:
                correct_hard += 1
            total += 1
    acc_hard = correct_hard / total if total else 0
    print(f"Hard accuracy: {acc_hard:.2%} ({correct_hard}/{total})")
    correct_soft = 0
    total = 0
    for person_id, imgs in tqdm(test_images.items(), desc="Evaluating soft"):
        for img in imgs:
            results = search_person(img, index, ids, model, device, k=5)
            if any(r[0] == person_id for r in results):
                correct_soft += 1
            total += 1
    acc_soft = correct_soft / total if total else 0
    print(f"Soft accuracy: {acc_soft:.2%} ({correct_soft}/{total})")
    return acc_hard, acc_soft

def recognize_face(query_image, index, ids, model, device, k=5):
    if index is None or ids is None:
        raise ValueError("Index or ids not initialized.")
    with torch.no_grad():
        tensor = preprocess_image(query_image).to(device)
        emb = model(tensor).squeeze().cpu().numpy()
    distances, indices = index.search(emb.reshape(1, -1), k)
    return [(ids[i], float(dist)) for i, dist in zip(indices[0], distances[0])]


def main():
    # Configuration: set paths and parameters here
    DATASET_PATH = "dataset/Extracted Faces/Extracted Faces"  # Path to dataset folder
    TEST_SIZE = 1             # Number of images per person for testing
    SOURCE_DIR = None         # e.g., "src_folder" or None to skip organizing
    DEST_DIR = None           # e.g., "dest_folder" or None to skip organizing
    SEED = 247                # Random seed for reproducibility
    INDEX_PATH = 'face_index.faiss'
    IDS_PATH = 'face_ids.pkl'

    # Limit PyTorch threads to avoid OpenMP conflicts
    torch.set_num_threads(1)

    device = get_device()

    if SOURCE_DIR and DEST_DIR:
        organize(SOURCE_DIR, DEST_DIR)

    print("Loading or creating database...")
    model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    index, ids = load_database(INDEX_PATH, IDS_PATH)
    if index is None or ids is None:
        print("No existing database found. Creating new from dataset.")
        train_imgs, test_imgs, errors = load_dataset(DATASET_PATH, test_size=TEST_SIZE, seed=SEED)
        print(f"Dataset loaded: {len(train_imgs)} people in training set")
        print(f"Number of errors: {len(set(errors))}")
        index, ids = process_database(train_imgs, model, device)
        save_database(index, ids, INDEX_PATH, IDS_PATH)
    else:
        train_imgs, test_imgs, errors = load_dataset(DATASET_PATH, test_size=TEST_SIZE, seed=SEED)

    print("Evaluating search quality...")
    try:
        evaluate_search(test_imgs, index, ids, model, device)
    except Exception as e:
        print(f"Evaluation skipped: {e}")

    # Example of registering a new person:
    # new_person_id = 'person_name'
    # new_image_paths = ['path/to/image1.jpg', 'path/to/image2.jpg']
    # index, ids = register_person(new_person_id, new_image_paths, model, device, index, ids)
    # save_database(index, ids, INDEX_PATH, IDS_PATH)
    # result = search_person(new_image_paths[0], index, ids, model, device, k=1)
    # print(f"Search result for newly registered: {result}")

if __name__ == "__main__":
    main()
