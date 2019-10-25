#!/bin/sh
git clone https://github.com/tesseract-ocr/tesseract.git
cd tesseract/
sudo apt-get install automake libtool -y
sudo apt-get install libleptonica-dev
./configure 
make -j8
sudo make install
sudo ldconfig
wget https://github.com/tesseract-ocr/tessdata/raw/master/eng.traineddata
sudo mv -v eng.traineddata /usr/local/share/tessdata/
wget https://github.com/tesseract-ocr/tessdata/raw/master/vie.traineddata
sudo mv -v vie.traineddata /usr/local/share/tessdata/
pip install pytesseract

