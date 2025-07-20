# 🧠 Natural Language Processing with NLTK

This notebook provides an introduction to **Natural Language Processing (NLP)** using the **NLTK library**, with a special focus on **tokenization** and **part-of-speech (POS) tagging**. It is designed to help users understand the basics of text analysis and linguistic annotation.

---

## 🛠️ Technologies Used

- 🐍 **Python**: Main programming language  
- 📚 **NLTK (Natural Language Toolkit)**: Python library for NLP  
- ✂️ **Punkt Tokenizer**: Used for sentence and word tokenization  
- 📖 **Brown Corpus**: A large English-language corpus used for training and testing NLP models  

---

## 🔄 Project Phases

### 📥 Phase 1: Importing Libraries

- Import the `nltk` library and necessary components for tokenization and POS tagging  
- Download the **Punkt tokenizer model** required to split text into sentences and words  

### 🧩 Phase 2: Tokenization

- Use `word_tokenize()` to split an example sentence into individual words  
- Tokenized example: `"ali goes to school"` → `["ali", "goes", "to", "school"]`  
- This step converts raw text into a list of tokens, which is essential for further text processing  

### 🏷️ Phase 3: Part-of-Speech Tagging (POS Tagging)

- Download the **averaged_perceptron_tagger** model used for POS tagging  
- Use `pos_tag()` to assign grammatical categories (e.g., noun, verb, adjective) to each token  
- Expected output: each word in the sentence is labeled with a POS tag  

### 📚 Phase 4: Using the Brown Corpus

- Download the **Brown Corpus**, a well-known collection of English texts categorized by genre  
- This corpus is widely used for training and evaluating NLP models  
- Explore its contents and structure to understand how real-world linguistic data is organized  

---

## ✅ Results & Conclusion

This notebook demonstrates basic concepts of NLP such as **tokenization** and **POS tagging** using the NLTK library.  
It serves as an essential first step for anyone interested in **natural language analysis** and **automated linguistic annotation**, utilizing existing corpora like the Brown Corpus to explore and process text.

---

## ✍️ Author

- **Kirmani Oussema**  
- [GitHub Profile](https://github.com/kirmanioussema12)

---
