#!/bin/zsh
# Compila la presentacion con tectonic. Usa fonts/ y tikzlib/ de DataMining/latex (ver su build.sh).
set -e
cd "$(dirname "$0")"
L=${LATEX_DIR:-$HOME/Documents/DataMining/latex}
N=PSet4_presentacion_Cazares_Rios_Diaz_Paredes
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp $L/fonts/* $L/tikzlib/* costo_por_lote_oscuro.png "$TMP/"
cp $N.tex "$TMP/"
tectonic -X compile --only-cached "$TMP/$N.tex"
cp "$TMP/$N.pdf" ../$N.pdf
cp "$TMP/$N.pdf" "${DESTINO:-$HOME/Documents/DataMining}/$N.pdf"
pdfinfo ../$N.pdf | grep Pages
