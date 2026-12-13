c1 = evaluate_student_search_results


index:
	uv run python3 -m src index 


public:
	uv run python3 -m src search_dataset data/datasets/public/AnsweredQuestions/dataset_docs_public.json 10 data/output/search_results
	uv run python3 -m src search_dataset data/datasets/public/AnsweredQuestions/dataset_code_public.json 10 data/output/search_results


private:
	uv run python3 -m src search_dataset data/datasets/private/AnsweredQuestions/dataset_docs_private.json 10 data/output/search_results
	uv run python3 -m src search_dataset data/datasets/private/AnsweredQuestions/dataset_code_private.json 10 data/output/search_results


both: public private


evaluate:
	@echo "Evaluating private datasets...........................................................................................\n"
	./moulinette $(c1) data/output/search_results/dataset_docs_private.json data/datasets/private/AnsweredQuestions/dataset_docs_private.json --k 10
	./moulinette $(c1) data/output/search_results/dataset_code_private.json data/datasets/private/AnsweredQuestions/dataset_code_private.json --k 10

	@echo "\n\nEvaluating public datasets...........................................................................................\n"
	./moulinette $(c1) data/output/search_results/dataset_docs_public.json data/datasets/public/AnsweredQuestions/dataset_docs_public.json --k 10
	./moulinette $(c1) data/output/search_results/dataset_code_public.json data/datasets/public/AnsweredQuestions/dataset_code_public.json --k 10


clean:
	rm -rf data/output data/processed
	rm -rf src/__pycache__