# Barchasini bir martada o'rnatish
!pip install --upgrade pip
!pip install pdfplumber python-docx numpy sentence-transformers faiss-cpu torch transformers datasets peft bitsandbytes

 
# dissert_ai_full_pipeline.py
# Colab-ready script: unzip docs -> chunk -> embed -> faiss -> LoRA fine-tune -> RAG+inference -> save docx
# Requirements: run in an environment with GPU if possible.
# -------------------------
# 0) Install dependencies (run in Colab cell)
# -------------------------
# !pip install -q faiss-cpu sentence-transformers transformers accelerate bitsandbytes peft datasets python-docx pdfplumber python-magic
# If you want GPU FAISS, install faiss-gpu via apt / conda in Colab Pro (optional)
# For QLoRA style 4-bit training you may need bitsandbytes >=0.39 and transformers >=4.30 etc.
# -------------------------
# 1) Imports & Config
# -------------------------
import os
import zipfile
import pickle
from pathlib import Path
from typing import List, Tuple
import pdfplumber
import docx

from google.colab import files
from docx import Document
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
# -------------------------
# CONFIG - tweak these
# -------------------------
CONFIG = {
    "ZIP_PATH": "/content/hujjalar_train.zip", # your zip on Colab (upload)
    "EXTRACT_DIR": "/content/docs_extracte",
    "CHUNK_SIZE": 700, # tokens/characters roughly; tune 512-800
    "CHUNK_OVERLAP": 120,
    "EMBED_MODEL": "intfloat/multilingual-e5-base", # sentence-transformer embedder
    "FAISS_INDEX_PATH": "/content/faiss_index.pkl",
    "TEXTS_PATH": "/content/chunks.pkl",
    "EMBEDDINGS_PATH": "/content/embeddings.npy",
    "HF_MODEL_NAME": "Qwen/Qwen3-4B-Instruct-2507", # change to your HF model
    "OUTPUT_DIR": "/content/outputs",
    "LORA_R": 16,
    "LORA_ALPHA": 32,
    "LORA_DROPOUT": 0.05,
    "EPOCHS": 3,
    "LEARNING_RATE": 1e-4,
    "BATCH_SIZE": 1, # per device
    "GRAD_ACC": 4,
    "TOP_K_RETRIEVE": 4,
    "DOCX_OUTPUT_DIR": "/content/word_outputs",
}
os.makedirs(CONFIG["EXTRACT_DIR"], exist_ok=True)
os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
os.makedirs(CONFIG["DOCX_OUTPUT_DIR"], exist_ok=True)
# -------------------------
# 2) Utilities: unzip & read docs
# -------------------------
def extract_zip(zip_path: str, dest: str):
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(dest)
    print(f"Extracted to {dest}")
def read_pdf(path: str) -> str:
    out = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    out.append(t)
    except Exception as e:
        print("pdf read error", path, e)
    return "\n".join(out)
def read_docx(path: str) -> str:
    try:
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        print("docx read error", path, e)
        return ""
def load_texts_from_folder(folder: str) -> List[Tuple[str,str]]:
    texts = []
    for root, _, files in os.walk(folder):
        for f in files:
            path = os.path.join(root, f)
            if f.lower().endswith(".pdf"):
                txt = read_pdf(path)
            elif f.lower().endswith(".docx"):
                txt = read_docx(path)
            elif f.lower().endswith(".txt"):
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read()
            else:
                continue
            if txt and txt.strip():
                texts.append((path, txt))
    print(f"Loaded {len(texts)} documents.")
    return texts
# -------------------------
# 3) Chunking (simple char-based, replace with token-aware if you want)
# -------------------------
def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    # naive by characters/words — for better control use tiktoken or tokenizer to split by tokens
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        j = i + chunk_size
        chunk = " ".join(words[i:j])
        chunks.append(chunk)
        i = j - overlap
    return chunks
def build_chunks(docs: List[Tuple[str,str]], chunk_size:int, overlap:int):
    chunk_texts = []
    metadata = []
    for path, text in docs:
        cs = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for c in cs:
            chunk_texts.append(c)
            metadata.append({"source": path})
    print(f"Built {len(chunk_texts)} chunks.")
    return chunk_texts, metadata
# -------------------------
# 4) Embeddings + FAISS
# -------------------------
def build_embeddings_and_faiss(texts: List[str], embed_model_name: str, save_paths: dict):
    embedder = SentenceTransformer(embed_model_name)
    # encode in batches
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    # save
    with open(save_paths["faiss"], "wb") as f:
        pickle.dump(index, f)
    np.save(save_paths["embeds"], embeddings)
    with open(save_paths["texts"], "wb") as f:
        pickle.dump(texts, f)
    print("FAISS index and embeddings saved.")
    return index, embeddings
def load_faiss_and_texts(faiss_path: str, texts_path: str):
    with open(faiss_path, "rb") as f:
        index = pickle.load(f)
    with open(texts_path, "rb") as f:
        texts = pickle.load(f)
    return index, texts
def retrieve_from_faiss(index, texts, query: str, embedder: SentenceTransformer, top_k: int=4):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(np.array(q_emb), top_k)
    results = []
    for i in I[0]:
        if i < len(texts):
            results.append(texts[i])
    return results
# -------------------------
# 5) Prepare LoRA model (kbit-friendly)
# -------------------------
def prepare_model_for_lora(model_name: str, use_4bit: bool = True):
    # bitsandbytes config (if using 8/4 bit)
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        # AutoModelForCausalLM + device_map="auto"
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")
    else:
        # 8-bit
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    # prepare for kbit training
    model = prepare_model_for_kbit_training(model)
    return model, tokenizer
def add_lora_to_model(model, r=16, lora_alpha=32, target_modules=None, bias="none"):
    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "up_proj", "down_proj"]
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=CONFIG["LORA_DROPOUT"],
        bias=bias,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model
# -------------------------
# 6) Convert chunk list to LM dataset for SFT
# -------------------------
def prepare_sft_dataset_from_chunks(chunks: List[str], tokenizer, max_length=1024):
    # Build prompts with input-output style for supervised tuning; here we use the chunk as context + instruct to summarize style
    data = []
    for c in chunks:
        prompt = f"### Instruction: Given the following source text, generate a formal academic summary paragraph suitable for a dissertation.\n\nSource:\n{c}\n\n### Response:\n"
        data.append({"text": prompt})
    ds = Dataset.from_list(data)
    def tokenize_fn(examples):
        out = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=max_length)
        out["labels"] = out["input_ids"].copy()
        return out
    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    return tokenized
# -------------------------
# 7) Trainer call for LoRA fine-tuning (SFT)
# -------------------------
def train_lora(model, tokenizer, train_dataset, output_dir, epochs=3, per_device_batch=1, grad_acc=4, lr=1e-4):
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_acc,
        num_train_epochs=epochs,
        learning_rate=lr,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(output_dir)
    print("LoRA fine-tuning finished and saved.")
    return trainer
# -------------------------
# 8) Prompt templates for dissertation sections
# -------------------------
TEMPLATES = {
    "kirish": (
        "Siz professional dissertatsiya yozuvchi ekspert bo'lib, kirish bo'limini quyidagi strukturada yozing:\n"
        "1) Mavzuning dolzarbligi\n2) Muammo qo'yilishi\n3) Tadqiqot maqsadi\n4) Tadqiqot vazifalari (4-7 ta)\n5) Predmet va obyekt\n6) Metodlar\n7) Ilmiy yangilik\n8) Amaliy ahamiyat\n\nKerakli joylar uchun RAG manbalardan iqtibos keltiring va manbani ko'rsating. Akademik tilda, 600-900 so'z."
    ),
    "adabiyot": (
        "Siz professional adabiyotlar sharhi yozuvchisiz. Kiritilgan manbalar asosida 1200-1500 so'zli adabiyotlar sharhini yozing: "
        "umumiy yo'nalish, mualliflar pozitsiyasi, farqlar va ilmiy bo'shliqlar. Tugatishda 10 ta manbani qisqacha ro'yxat qiling."
    ),
    "metod": (
        "Metodologiya bo'limini yozing: tadqiqot dizayni, namuna, ma'lumot yig'ish usullari, o'lchovlar, statistika va regressiya modellari, cheklovlar."
    ),
    "natija": (
        "Natijalar bo'limini yozing: jadval va grafiklar sharhi, statistik natijalar, regressiya chiqqan bo'lsa ta'rifi, muhokama va amaliy talqin."
    ),
    "xulosa": (
        "Xulosa va takliflarni yozing: 1) umumiy xulosalar, 2) amaliy takliflar, 3) nazariy xulosalar, 4) kelajak tadqiqot yo'nalishlari."
    ),
}
# -------------------------
# 9) Inference: RAG + fine-tuned model usage
# -------------------------
def make_prompt_with_context(section_template: str, query: str, retrieved_chunks: List[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = (
        "Siz ilmiy dissertatsiya yozish bo'yicha ekspert modelsiz.\n\n"
        f"Manbalar (RAG ustidan olingan):\n{context}\n\n"
        f"TOPSHIRIQ:\n{section_template}\n\n"
        f"Mavzu: {query}\n\n"
        "Iltimos, manbalarga muvofiq, iqtiboslar bilan va akademik tilda yozing.\n"
    )
    return prompt
def generate_section(model, tokenizer, device, prompt_text: str, max_new_tokens: int = 800):
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0, top_p=0.95)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text
# -------------------------
# 10) Save to Word
# -------------------------
def save_docx(text: str, filename: str):
    doc = Document()
    for paragraph in text.split("\n\n"):
        doc.add_paragraph(paragraph.strip())
    path = os.path.join(CONFIG["DOCX_OUTPUT_DIR"], filename)
    doc.save(path)
    print("Saved docx:", path)
    return path
# -------------------------
# 11) Main pipeline example
# -------------------------
def main_pipeline(run_finetune: bool = False, use_existing_index: bool = False):
    # 1. Extract
    extract_zip(CONFIG["ZIP_PATH"], CONFIG["EXTRACT_DIR"])
    # 2. Load docs
    docs = load_texts_from_folder(CONFIG["EXTRACT_DIR"])
    # 3. Chunk
    chunks, metadata = build_chunks(docs, chunk_size=CONFIG["CHUNK_SIZE"], overlap=CONFIG["CHUNK_OVERLAP"])
    # 4. Build or load FAISS
    faiss_paths = {"faiss": CONFIG["FAISS_INDEX_PATH"], "embeds": CONFIG["EMBEDDINGS_PATH"], "texts": CONFIG["TEXTS_PATH"]}
    if use_existing_index and os.path.exists(CONFIG["FAISS_INDEX_PATH"]) and os.path.exists(CONFIG["TEXTS_PATH"]):
        index, texts = load_faiss_and_texts(CONFIG["FAISS_INDEX_PATH"], CONFIG["TEXTS_PATH"])
        embedder = SentenceTransformer(CONFIG["EMBED_MODEL"])
        print("Loaded existing FAISS index.")
    else:
        embedder = SentenceTransformer(CONFIG["EMBED_MODEL"])
        index, embeddings = build_embeddings_and_faiss(chunks, CONFIG["EMBED_MODEL"], faiss_paths)
        texts = chunks
    # 5. Prepare model & tokenizer (optionally fine-tune LoRA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    model, tokenizer = prepare_model_for_lora(CONFIG["HF_MODEL_NAME"], use_4bit=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    # add LoRA
    model = add_lora_to_model(model, r=CONFIG["LORA_R"], lora_alpha=CONFIG["LORA_ALPHA"])
    model.to(device)
    if run_finetune:
        # prepare dataset for SFT using chunk summaries
        sft_dataset = prepare_sft_dataset_from_chunks(texts, tokenizer, max_length=1024)
        # Train
        train_lora(model, tokenizer, sft_dataset, CONFIG["OUTPUT_DIR"], epochs=CONFIG["EPOCHS"],
                   per_device_batch=CONFIG["BATCH_SIZE"], grad_acc=CONFIG["GRAD_ACC"], lr=CONFIG["LEARNING_RATE"])
        # reload fine-tuned weights (if trainer saved)
        model = AutoModelForCausalLM.from_pretrained(CONFIG["OUTPUT_DIR"], device_map="auto")
        model = get_peft_model(model, LoraConfig(r=CONFIG["LORA_R"], lora_alpha=CONFIG["LORA_ALPHA"], target_modules=["q_proj","v_proj"], lora_dropout=CONFIG["LORA_DROPOUT"], bias="none", task_type="CAUSAL_LM"))
    # 6. Example: generate "kirish" section for given topic
    topic = "Yoshlar bandligi va iqtisodiy ta’sir (Oʻzbekiston misoli)"
    retrieved = retrieve_from_faiss(index, texts, topic, embedder, top_k=CONFIG["TOP_K_RETRIEVE"])
    prompt = make_prompt_with_context(TEMPLATES["kirish"], topic, retrieved)
    section_text = generate_section(model, tokenizer, device, prompt, max_new_tokens=900)
    # 7. Save to docx
    filename = "1_kirish.docx"
    save_docx(section_text, filename)
    print("Pipeline finished. Outputs in:", CONFIG["DOCX_OUTPUT_DIR"])
# -------------------------
# If executed as main (in notebook, call main_pipeline)
# -------------------------
if __name__ == "__main__":
    # Example run - do not auto-run heavy training here; set run_finetune=True to run SFT.
    main_pipeline(run_finetune=False, use_existing_index=False)
 
 
# ==== FINAL – 100% ISHLAYDIGAN VERSIYA (bitta cell) ====

# 1. Indeks va modelni yuklaymiz (global qilamiz)
main_pipeline(run_finetune=True, use_existing_index=True)

# Muhim qism: main_pipeline ichidagi o‘zgaruvchilarni global qilish uchun qayta yuklaymiz
from pickle import load

# FAISS va chunklarni qayta yuklaymiz
with open(CONFIG["FAISS_INDEX_PATH"], "rb") as f:
    index = load(f)
with open(CONFIG["TEXTS_PATH"], "rb") as f:
    texts = load(f)

embedder = SentenceTransformer(CONFIG["EMBED_MODEL"])

# Model va tokenizerni qayta yuklaymiz (tezroq va xatosiz)
model = AutoModelForCausalLM.from_pretrained(
    CONFIG["HF_MODEL_NAME"],
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True,
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(CONFIG["HF_MODEL_NAME"], trust_remote_code=True)

print("Hammasi tayyor – endi AI yozadi!")

# 2. AI yozuvchi funksiya
def ai_yoz(mavzu: str, bolim: str = "kirish"):
    topilganlar = retrieve_from_faiss(index, texts, mavzu, embedder, top_k=10)
    prompt = make_prompt_with_context(TEMPLATES[bolim], mavzu, topilganlar)
    javob = generate_section(model, tokenizer, "cuda", prompt, max_new_tokens=3000)
    
    print("\n" + "█" * 100)
    print(f"MAVZU: {mavzu}")
    print(f"BO‘LIM: {bolim.upper()}")
    print("█" * 100)
    print(javob)
    print("█" * 100)
    
    fayl_nomi = f"{bolim}_{mavzu.replace(' ', '_')[:50]}.docx"
    save_docx(javob, fayl_nomi)
    print(f"Word fayl saqlandi: /content/word_outputs/{fayl_nomi}\n")

# 3. HOZIR SINAB KO‘RING – darrov ishlaydi!
ai_yoz("O‘zbekistonda yoshlar bandligi muammolari va uni hal qilish yo‘llari", "kirish")
```!rm -f fine_tuned_model.zip
!zip -r fine_tuned_model.zip /content/outputs


# faiss_index.pkl faylini yuklab olish
files.download("/content/faiss_index.pkl")

# chunks.pkl faylini yuklab olish
files.download("/content/chunks.pkl")

# embeddings.npy faylini yuklab olish
files.download("/content/embeddings.npy")
