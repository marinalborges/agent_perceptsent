# Bibliotecas
import json
import io
import warnings
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
import torch
import clip
from PIL import Image, UnidentifiedImageError
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from google import genai
from huggingface_hub import login

marina_pessoal_key = "AIzaSyDvIU_oOm82c4guHYfpnB-LS9npQaCwy4w"
marina_utfpr_key = "AIzaSyC4aY48bF8p9gWXkWWO0AU4wm-Ar4A0ptQ"
key = marina_pessoal_key

marina_hugging_face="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"


gemini_model = "gemini-2.5-flash"


login(marina_hugging_face)

# Configurações
pd.set_option('display.max_columns', None)
warnings.filterwarnings("ignore", category=FutureWarning)


# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# CLIP separado (evita sobrescrita)
clip_model, preprocess = clip.load("ViT-B/32", device=device)

# gemini
client = genai.Client(api_key=key)