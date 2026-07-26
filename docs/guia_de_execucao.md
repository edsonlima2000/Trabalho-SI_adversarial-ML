# Guia de execução

Execute os comandos na raiz do projeto, com o ambiente virtual ativado.

```powershell
pip install -r requirements.txt
python -m src.train_standard
python -m src.train_adversarial
python -m src.evaluate
streamlit run app/streamlit_app.py
```

O download inicial do Fashion-MNIST requer internet. Os comandos de treino
mostram o progresso por época e gravam o mesmo conteúdo em logs. A aplicação
fica disponível, por padrão, em `http://localhost:8501`.

Para repetir o experimento, apague apenas os checkpoints e resultados gerados
ou simplesmente execute os comandos novamente; os arquivos são sobrescritos.
