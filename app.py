from flask import Flask, request, render_template, redirect, url_for
from bs4 import BeautifulSoup
import requests
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import nltk
import torch
import re

# Initialize Flask app
app = Flask(__name__)

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
except:
    pass

# Initialize models with better error handling
text_generator = None
summarization_tokenizer = None
summarization_model = None

try:
    text_generator = pipeline("text-generation", model="gpt2")
except Exception as e:
    print(f"Error loading text generation model: {e}")

try:
    summarization_tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    summarization_model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")
except Exception as e:
    print(f"Error loading summarization model: {e}")

def is_valid_url(url):
    """Validate URL format"""
    regex = re.compile(
        r'^(?:http|ftp)s?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+(?:[A-Z]{2,6}\.?|[A-Z0-9-]{2,}\.?)|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    return re.match(regex, url) is not None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    text = request.form.get('text', '').strip()
    if not text:
        return render_template('results.html', error="No text provided", operation="Summary")
    
    summary = generate_summary(text)
    return render_template('results.html', original_text=text, result=summary, operation="Summary")

@app.route('/generate', methods=['POST'])
def generate():
    prompt = request.form.get('prompt', '').strip()
    if not prompt:
        return render_template('results.html', error="No prompt provided", operation="Generated Text")
    
    generated_text = generate_text(prompt)
    return render_template('results.html', original_text=prompt, result=generated_text, operation="Generated Text")

@app.route('/summarize_url', methods=['POST'])
def summarize_url():
    url = request.form.get('url', '').strip()
    
    if not url:
        return render_template('results.html', error="No URL provided", operation="URL Summary")
    
    if not is_valid_url(url):
        return render_template('results.html', error="Invalid URL format", operation="URL Summary")
    
    try:
        text = extract_text_from_url(url)
        if not text.strip():
            return render_template('results.html', error="No text could be extracted from URL", operation="URL Summary")
        
        summary = generate_summary(text)
        return render_template('results.html', 
                             original_text=f'URL: {url}\n\nExtracted Text: {text[:500]}...', 
                             result=summary, 
                             operation="URL Summary")
    except Exception as e:
        return render_template('results.html', error=f"Error processing URL: {str(e)}", operation="URL Summary")

def extract_text_from_url(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, timeout=15, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Get text from paragraphs and other content elements
        text_elements = soup.find_all(['p', 'article', 'main', 'div'])
        text = ' '.join(element.get_text().strip() for element in text_elements if element.get_text().strip())
        
        if not text:
            # Fallback to general text extraction
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)

        return text[:10000]  # Limit text length
    
    except requests.exceptions.RequestException as e:
        raise Exception(f"Failed to fetch URL: {e}")

def generate_summary(text, sentences_count=3):
    # Try transformers model first
    if summarization_model and summarization_tokenizer:
        try:
            inputs = summarization_tokenizer([text], max_length=1024, return_tensors="pt", truncation=True)
            summary_ids = summarization_model.generate(
                inputs['input_ids'], 
                max_length=150, 
                min_length=30, 
                num_beams=4, 
                early_stopping=True
            )
            summary = summarization_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            return summary
        except Exception as e:
            print(f"Transformers summary error: {e}")
            # Fall through to LSA summarizer
    
    # Fall back to LSA summarizer
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary_sentences = summarizer(parser.document, sentences_count)
        return ' '.join(str(sentence) for sentence in summary_sentences)
    except Exception as e:
        return f"Error generating summary: {e}"

def generate_text(prompt, max_length=100):
    if text_generator:
        try:
            generated = text_generator(
                prompt, 
                max_length=max_length, 
                num_return_sequences=1,
                truncation=True
            )
            return generated[0]['generated_text']
        except Exception as e:
            return f"Error generating text: {e}"
    else:
        return "Text generation service is currently unavailable. Please try again later."

if __name__ == '__main__':
    app.run(debug=True)
