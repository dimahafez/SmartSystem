import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import shutil
from collections import defaultdict
import random
import pickle
from facenet_pytorch import MTCNN
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import faiss
from facenet_pytorch import InceptionResnetV1

DATASET_PATH = "dataset/Extracted Faces/Extracted Faces"
TEST_SIZE = 1
SOURCE_DIR = None
DEST_DIR = None
SEED = 247
INDEX_PATH = 'face_index.faiss'
IDS_PATH = 'face_ids.pkl'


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



def _compute_embedding_from_pil_or_path(img, model, device, normalize=True):
    with torch.no_grad():
        tensor = preprocess_image(img).to(device)
        emb = model(tensor).squeeze().cpu().numpy().astype('float32')
    if normalize:
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
    return emb


def process_database(images_by_person, model, device, normalize=True):
    """
    Build a FAISS index that stores one embedding per image. ids list will contain
    the person_id for each embedding (so a person may appear multiple times).
    """
    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass

    embeddings = []
    ids = []
    id =1;
    for person_id, imgs in tqdm(images_by_person.items(), desc="Processing people"):
        if id > 100: break;
        for img in imgs:
            emb = _compute_embedding_from_pil_or_path(img, model, device, normalize=normalize)
            embeddings.append(emb)
            ids.append(id)
        id=id+1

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



def _reconstruct_all_embeddings(index):
    """Reconstruct all vectors from an index. Works with IndexFlatL2.
    Uses reconstruct_n if available, else falls back to looping reconstruct.
    Returns numpy array of shape (ntotal, dim).
    """
    ntotal = index.ntotal
    if ntotal == 0:
        return np.zeros((0, 0), dtype='float32')
    try:

        emb = index.reconstruct_n(0, ntotal)
        return np.array(emb, dtype='float32')
    except Exception:

        out = []
        for i in range(ntotal):
            vec = faiss.vector_to_array(index.reconstruct(i))
            out.append(vec)
        return np.array(out, dtype='float32')


def delete_person(person_id, index, ids, index_path='face_index.faiss', ids_path='face_ids.pkl'):
    embeddings = _reconstruct_all_embeddings(index)

    keep_embeddings = []
    keep_ids = []
    for emb, pid in zip(embeddings, ids):
        if pid != person_id:
            keep_embeddings.append(emb)
            keep_ids.append(pid)

    if not keep_embeddings:

        print("Warning: removed all entries. Creating empty index.")
        new_index = None
        new_ids = []

        if os.path.exists(index_path):
            os.remove(index_path)
        if os.path.exists(ids_path):
            os.remove(ids_path)
        return new_index, new_ids

    emb_array = np.array(keep_embeddings, dtype='float32')
    dim = emb_array.shape[1]
    new_index = faiss.IndexFlatL2(dim)
    new_index.add(emb_array)


    faiss.write_index(new_index, index_path)
    with open(ids_path, 'wb') as f:
        pickle.dump(keep_ids, f)

    print(f"Person '{person_id}' deleted successfully. New index size: {len(keep_ids)}")
    return new_index, keep_ids


def register_person(person_id, image_paths, model, device, index=None, ids=None, normalize=True, index_path=INDEX_PATH, ids_path=IDS_PATH):
    emb_list = []
    for img in image_paths:
        emb = _compute_embedding_from_pil_or_path(img, model, device, normalize=normalize)
        emb_list.append(emb)

    if not emb_list:
        raise ValueError("No images provided for registration.")

    emb_array = np.array(emb_list, dtype='float32')

    if index is None or ids is None:
        dim = emb_array.shape[1]
        index = faiss.IndexFlatL2(dim)
        ids = []

    index.add(emb_array)

    ids.extend([person_id] * emb_array.shape[0])


    save_database(index, ids, index_path, ids_path)
    print(f"Registered person '{person_id}' with {len(image_paths)} images.")
    return index, ids


def add_image_to_person(person_id, new_image, model, device, index, ids, index_path=INDEX_PATH, ids_path=IDS_PATH, normalize=True):

    emb = _compute_embedding_from_pil_or_path(new_image, model, device, normalize=normalize)
    emb = emb.astype('float32')

    if index is None or ids is None:
        dim = emb.shape[0]
        index = faiss.IndexFlatL2(dim)
        ids = []

    index.add(np.expand_dims(emb, axis=0))
    ids.append(person_id)

    save_database(index, ids, index_path, ids_path)
    print(f"Added 1 image for '{person_id}'. New DB size: {len(ids)}")
    return index, ids


def search_person(query_image, index, ids, model, device, k=5, normalize=True):
    mtcnn = MTCNN(image_size=128, margin=0, keep_all=False, device=device)
    if index is None or ids is None:
        raise ValueError("Index or ids not initialized.")


    if not isinstance(query_image, Image.Image):
        img = Image.open(query_image).convert('RGB')
    else:
        img = query_image

    face = mtcnn(img)
    if face is None:
        raise ValueError("No face detected in query image.")

    with torch.no_grad():
        tensor = face.unsqueeze(0).to(device)
        emb = model(tensor).squeeze().cpu().numpy().astype('float32')
    if normalize:
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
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
    return search_person(query_image, index, ids, model, device, k=k)


def main():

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

    results = recognize_face("dataset/Face Data/Face Dataset/1/1.jpg", index, ids, model, device)
    if results:
        if(results[0][1] <0.7):
            closest_id = results[0][0]
            print(f"Closest person ID: {closest_id}")
            dest = results[0][1]
            print(f"Closest person dest: {dest}")

        else:
            closest_id = results[0][0]
            print(f"person not found Closest person ID: {closest_id}")
            dest = results[0][1]
            print(f"Closest person dest: {dest}")
    else:
        print("No results found.")

if __name__ == "__main__":
    main()
