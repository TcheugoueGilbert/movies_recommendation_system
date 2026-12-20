.PHONY: install train evaluate report test app docker

install:
	pip install -r requirements.txt && pip install -e .
train:
	movierec train
evaluate:
	movierec evaluate
report:
	movierec report
test:
	python -m pytest -q
app:
	streamlit run app/streamlit_app.py
docker:
	docker build -t movie-recommender . && docker run -p 8501:8501 -e TMDB_API_KEY=$$TMDB_API_KEY movie-recommender
