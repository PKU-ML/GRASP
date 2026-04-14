from huggingface_hub import snapshot_download
from huggingface_hub import hf_hub_download
import shutil
import os.path as osp
from torch_geometric.data import download_url
import zipfile
import os


HF_REPO_ID = "WFRaain/TAG_datasets"


def download_hf_file(repo_id,
                     filename,
                     local_dir,
                     subfolder=None,
                     repo_type="dataset",
                     cache_dir=None,
                     ):

    hf_hub_download(repo_id=repo_id, subfolder=subfolder, filename=filename, repo_type=repo_type,
                    local_dir=local_dir, local_dir_use_symlinks=False, cache_dir=cache_dir, force_download=True)
    if subfolder is not None:
        shutil.move(osp.join(local_dir, subfolder, filename), osp.join(local_dir, filename))
        shutil.rmtree(osp.join(local_dir, subfolder))
    return osp.join(local_dir, filename)



def move_files_in_dir(source_dir: str, target_dir: str):
    # gather all files
    allfiles = os.listdir(source_dir)

    # iterate on all files to move them to destination folder
    for f in allfiles:
        src_path = os.path.join(source_dir, f)
        dst_path = os.path.join(target_dir, f)
        shutil.move(src_path, dst_path)


def maybe_log(path: str, log=True):
    if log:
        print('Extracting', path)


def extract_zip(path: str, folder: str, log: bool = True):
    r"""Extracts a zip archive to a specific folder.
    Args:
        path (string): The path to the tar archive.
        folder (string): The folder.
        log (bool, optional): If :obj:`False`, will not print anything to the
            console. (default: :obj:`True`)
    """
    maybe_log(path, log)
    with zipfile.ZipFile(path, 'r') as f:
        f.extractall(folder)



def download_planoid():
    download_hf_file(HF_REPO_ID, subfolder="Pubmed", filename="pubmed.pt", local_dir="PubMed")
    download_hf_file(HF_REPO_ID, subfolder="Pubmed", filename="pubmed.json", local_dir="PubMed")


def download_arxiv():
    zip_url = "http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
    node_text_url = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv"
    raw_dir = "arxiv"
    _ = download_url(node_text_url, raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="arxiv", filename="arxiv.json", local_dir=raw_dir)
    path = download_url(zip_url, raw_dir)
    extract_zip(path,raw_dir)
    os.unlink(path)
    dir_name = osp.join(raw_dir, "arxiv")
    move_files_in_dir(osp.join(dir_name, "raw"), raw_dir)
    move_files_in_dir(osp.join(dir_name, "mapping"), raw_dir)
    move_files_in_dir(osp.join(dir_name, "split/time"), raw_dir)
    shutil.rmtree(dir_name)


def download_wikics():
    raw_dir = "wikics/raw"
    download_hf_file(HF_REPO_ID, subfolder="wikics", filename="metadata.json", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="wikics", filename="data.json", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="wikics", filename="wikics.json", local_dir=raw_dir)


def download_products():
    raw_dir = "products/raw"
    download_hf_file(HF_REPO_ID, subfolder="products", filename="ogbn-products_subset.pt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="products", filename="labelidx2productcategory.csv.gz", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="products", filename="ogbn-products_subset.csv.gz", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="products", filename="products.json", local_dir=raw_dir)


def download_fb15k237():
    raw_dir = "fb15k237/raw"
    download_hf_file(HF_REPO_ID, subfolder="FB15K237", filename="entity2wikidata.json", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="FB15K237", filename="test.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="FB15K237", filename="train.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="FB15K237", filename="valid.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="FB15K237", filename="fb15k237.json", local_dir=raw_dir)


def download_wn18rr():
    raw_dir = "wb18rr/raw"
    download_hf_file(HF_REPO_ID, subfolder="WN18RR", filename="entity2text.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="WN18RR", filename="test.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="WN18RR", filename="valid.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="WN18RR", filename="train.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="WN18RR", filename="wn18rr.json", local_dir=raw_dir)


def download_ml1m():
    data_url = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
    root = "."
    raw_dir = "ml-1m/raw"
    
    path = download_url(data_url, root)
    extract_zip(path, root)
    os.remove(path)
    download_hf_file(HF_REPO_ID, subfolder="ml1m", filename="occupation.csv", local_dir=raw_dir)


def download_wikikg90m():
    data_url = 'https://dgl-data.s3-accelerate.amazonaws.com/dataset/OGB-LSC/wikikg90m-v2.zip'
    mapping_url = "http://snap.stanford.edu/ogb/data/lsc/mapping/wikikg90mv2_mapping.zip"

    root = "."
    raw_dir = "wikikg90m-v2/raw"
    processed_dir = "wikikg90m-v2/processed"

    data_path = download_url(data_url, root)
    extract_zip(osp.join(root, "wikikg90m-v2.zip"), raw_dir)
    os.remove(data_path)
    mapping_path = download_url(mapping_url, root)
    extract_zip(osp.join(root, "wikikg90mv2_mapping.zip"), processed_dir)
    os.remove(mapping_path)


def download_chemmol():
    raw_dir = "chemmol/raw"
    download_hf_file(HF_REPO_ID, subfolder="chemmol", filename="id2element.csv", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="chemmol", filename="mol_label_desc.json", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="chemmol", filename="prompt_pretrain.json", local_dir=raw_dir)


def download_explanation_graph():
    raw_dir = "expla_graph/raw"
    download_hf_file(HF_REPO_ID, subfolder="explagraph", filename="expla_graph_split.pt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="explagraph", filename="train_dev.tsv", local_dir=raw_dir)



def download_scene_graph():
    root = "."
    raw_dir = "scene_graph/raw"
    download_hf_file(HF_REPO_ID, subfolder="scenegraph", filename="sceneGraphs.zip", local_dir=root)
    extract_zip(osp.join(root, "sceneGraphs.zip"), raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="scenegraph", filename="scene_graph_split.pt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="scenegraph", filename="questions.csv", local_dir=raw_dir)


def download_wiki_graph():
    raw_dir = "wiki_graph/raw"
    download_hf_file(HF_REPO_ID, subfolder="wikiGraph", filename="wikiGraph.json", local_dir=raw_dir)


def download_protein_hs():
    raw_dir = "protein_hs/raw"
    download_hf_file(HF_REPO_ID, subfolder="protein_hs", filename="protein_names.txt", local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="protein_hs", filename="protein_desc.json", local_dir=raw_dir)


def download_mag240m():
    data_url = 'https://dgl-data.s3-accelerate.amazonaws.com/dataset/OGB-LSC/mag240m_kddcup2021.zip'
    mapping_url = "http://snap.stanford.edu/ogb/data/lsc/mapping/mag240m_mapping.zip"
    root = "."
    raw_dir = "mag240m/raw"   
    data_path = download_url(data_url, root)
    extract_zip(osp.join(root, "mag240m_kddcup2021.zip"), raw_dir)
    os.remove(data_path)
    mapping_path = download_url(mapping_url, root)
    extract_zip(osp.join(root, "mag240m_mapping.zip"), raw_dir)
    os.remove(mapping_path)
    download_hf_file(HF_REPO_ID, subfolder="mag240m", filename="mag240m.json",  local_dir=raw_dir)
    download_hf_file(HF_REPO_ID, subfolder="mag240m", filename="new_split_dict.pt", local_dir=raw_dir)


download_mag240m()