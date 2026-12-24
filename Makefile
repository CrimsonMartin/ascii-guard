.PHONY: paper check
paper:
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode main.tex
	cd paper && bibtex main
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode main.tex
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode main.tex

check:
	python3 smoke.py
