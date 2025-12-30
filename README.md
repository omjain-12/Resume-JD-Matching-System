# Resume–JD Matcher (TensorFlow/Keras)

A minimal resume vs. job-description matching pipeline built with TensorFlow/Keras. Includes a lightweight encoder, cosine scoring, and a small Flask API for inference.

## Project layout
- src/config/config.py — hyperparameters and job taxonomy
- src/preprocess/text.py — deterministic text cleaning
- src/models/encoder.py — Keras encoder (TextVectorization + Embedding + pooling)
- src/models/similarity.py — cosine-to-percentage utility
- src/pipeline/matcher.py — scoring and top-N role retrieval
- src/data/loader.py — CSV ingestion and train/val split helpers
- src/api/server.py — Flask app factory
- train.py — train and save the encoder
- serve.py — run the inference API

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Training CSV columns (see data/sample_train.csv):
- resume — resume text
- job_description — JD text
- match_score — 0–100 similarity target (optional; defaults to 100 if missing)

## Train
```bash
python train.py --train_csv data/sample_train.csv --epochs 5 --batch_size 32
```
Saves the encoder to artifacts/model by default.

## Serve
```bash
python serve.py  # uses PORT env var or 5000
```
Example request:
```bash
curl -X POST http://localhost:5000/match \
  -H "Content-Type: application/json" \
  -d '{"resume_text":"Software engineer Python","job_description":"Backend engineer Python"}'
```

## Notes
- No external APIs or proprietary assets are required.
- Large artifacts, screenshots, and notebooks were removed for a clean release.
- Update the job taxonomy in src/config/config.py to match your roles.

1. **SBERT (Recommended)**  
   - Uses Sentence Transformers for semantic similarity  
   - Trained on job description–resume pairs  

2. **GloVe**  
   - Word embedding–based matching  
   - Uses average word vectors  

3. **Doc2Vec**  
   - Document embedding approach  
   - Trained on a resume corpus  

---

## Data Sources

| Dataset                        | Source                                                        |
|--------------------------------|---------------------------------------------------------------|
| job_cv_supervised              | [Hugging Face](https://huggingface.co/datasets/bwbayu/job_cv_supervised)       |
| resume-job-description-fit     | [Hugging Face](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) |
| Resume-Dataset                 | [Hugging Face](https://huggingface.co/datasets/InferencePrince555/Resume-Dataset)       |
| IT Job Post Descriptions       | [Kaggle](https://www.kaggle.com/datasets/mscgeorges/itjobpostdescriptions)         |

---

## Job Taxonomy

The system matches resumes to these roles:

- System Administrator  
- Database Administrator  
- Web Developer  
- Security Analyst  
- Network Administrator  
- Data Scientist  
- DevOps Engineer  
- Cloud Engineer  
- Machine Learning Engineer  
- Software Engineer  

---

## Configuration

Edit **`config.py`** to:

- Change active model  
- Modify job taxonomy  
- Add/remove datasets  
- Adjust model parameters  

---

## Contributing

1. Fork the repository  
2. Create your feature branch (`git checkout -b feature/your-feature`)  
3. Commit your changes (`git commit -m 'Add some feature'`)  
4. Push to the branch (`git push origin feature/your-feature`)  
5. Open a pull request  

---

## License

This project is licensed under the MIT License. See the LICENSE file for details.

---

## Contact

For questions or feedback, reach out at:  
[randikanilupul123@gmail.com](mailto:randikanilupul123@gmail.com)
