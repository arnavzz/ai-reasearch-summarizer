#!/usr/bin/env python3
"""
Create a sample PDF for testing the PDF parser
"""

import fitz  # PyMuPDF
import os

def create_sample_research_paper():
    """Create a sample research paper PDF for testing"""
    
    # Create a new PDF document
    doc = fitz.open()
    
    # Page 1 - Title and Abstract
    page1 = doc.new_page()
    
    # Title (large, bold)
    title_rect = fitz.Rect(50, 50, 550, 100)
    page1.insert_text(title_rect.tl, "Machine Learning Approaches to Natural Language Processing", 
                     fontsize=18)
    
    # Authors
    authors_rect = fitz.Rect(50, 110, 550, 140)
    page1.insert_text(authors_rect.tl, "John Smith, Jane Doe, Bob Johnson", 
                     fontsize=12)
    
    # Abstract heading
    abstract_rect = fitz.Rect(50, 160, 550, 180)
    page1.insert_text(abstract_rect.tl, "Abstract", 
                     fontsize=14)
    
    # Abstract content
    abstract_content = """This paper presents a comprehensive study of machine learning approaches 
to natural language processing. We explore various techniques including deep learning, 
transformer models, and traditional statistical methods. Our experiments demonstrate 
significant improvements in text classification and sentiment analysis tasks."""
    
    abstract_text_rect = fitz.Rect(50, 190, 550, 300)
    page1.insert_text(abstract_text_rect.tl, abstract_content, 
                     fontsize=11)
    
    # Introduction heading
    intro_rect = fitz.Rect(50, 320, 550, 340)
    page1.insert_text(intro_rect.tl, "1. Introduction", 
                     fontsize=14)
    
    # Introduction content
    intro_content = """Natural language processing (NLP) has become increasingly important 
in the era of big data and artificial intelligence. This field combines computational 
linguistics with machine learning to enable computers to understand and process human language."""
    
    intro_text_rect = fitz.Rect(50, 350, 550, 450)
    page1.insert_text(intro_text_rect.tl, intro_content, 
                     fontsize=11)
    
    # Page 2 - Methods and Results
    page2 = doc.new_page()
    
    # Methods heading
    methods_rect = fitz.Rect(50, 50, 550, 70)
    page2.insert_text(methods_rect.tl, "2. Methods", 
                     fontsize=14)
    
    # Methods content
    methods_content = """We employed several machine learning algorithms in our study:
    
2.1 Deep Learning Models
We implemented convolutional neural networks (CNNs) and recurrent neural networks (RNNs) 
for text classification tasks. The models were trained on large datasets with appropriate 
preprocessing steps.

2.2 Transformer Architecture
We utilized pre-trained transformer models such as BERT and GPT for various NLP tasks. 
Fine-tuning was performed on domain-specific datasets to improve performance."""
    
    methods_text_rect = fitz.Rect(50, 80, 550, 300)
    page2.insert_text(methods_text_rect.tl, methods_content, 
                     fontsize=11)
    
    # Results heading
    results_rect = fitz.Rect(50, 320, 550, 340)
    page2.insert_text(results_rect.tl, "3. Results", 
                     fontsize=14)
    
    # Results content
    results_content = """Our experiments yielded promising results across multiple evaluation metrics:

- Text classification accuracy: 94.2%
- Sentiment analysis F1-score: 0.89
- Named entity recognition precision: 91.5%

The transformer-based models consistently outperformed traditional approaches."""
    
    results_text_rect = fitz.Rect(50, 350, 550, 500)
    page2.insert_text(results_text_rect.tl, results_content, 
                     fontsize=11)
    
    # Page 3 - Discussion and Conclusion
    page3 = doc.new_page()
    
    # Discussion heading
    discussion_rect = fitz.Rect(50, 50, 550, 70)
    page3.insert_text(discussion_rect.tl, "4. Discussion", 
                     fontsize=14)
    
    # Discussion content
    discussion_content = """The results demonstrate the effectiveness of modern machine learning 
approaches for NLP tasks. The superior performance of transformer models can be attributed 
to their attention mechanisms and pre-training on large corpora.

However, computational requirements remain a challenge for deployment in resource-constrained 
environments. Future work should focus on model compression and efficiency improvements."""
    
    discussion_text_rect = fitz.Rect(50, 80, 550, 250)
    page3.insert_text(discussion_text_rect.tl, discussion_content, 
                     fontsize=11)
    
    # Conclusion heading
    conclusion_rect = fitz.Rect(50, 270, 550, 290)
    page3.insert_text(conclusion_rect.tl, "5. Conclusion", 
                     fontsize=14)
    
    # Conclusion content
    conclusion_content = """This study provides valuable insights into the application of machine 
learning for natural language processing. Our findings suggest that transformer-based models 
offer significant advantages for most NLP tasks, though traditional methods may still be 
relevant in specific scenarios.

Future research directions include exploring more efficient architectures and investigating 
multi-modal approaches that combine text with other data types."""
    
    conclusion_text_rect = fitz.Rect(50, 300, 550, 450)
    page3.insert_text(conclusion_text_rect.tl, conclusion_content, 
                     fontsize=11)
    
    # References heading
    references_rect = fitz.Rect(50, 470, 550, 490)
    page3.insert_text(references_rect.tl, "References", 
                     fontsize=14)
    
    # Save the PDF
    output_path = "sample_research_paper.pdf"
    doc.save(output_path)
    doc.close()
    
    return output_path

def create_simple_pdf():
    """Create a simple PDF without clear headings for fallback testing"""
    doc = fitz.open()
    
    # Page 1
    page1 = doc.new_page()
    content1 = """This is a simple document without clear section headings.
It contains multiple paragraphs of text that should be processed
using the page-based fallback mechanism.

Lorem ipsum dolor sit amet, consectetur adipiscing elit. 
Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.
Ut enim ad minim veniam, quis nostrud exercitation ullamco."""
    
    text_rect1 = fitz.Rect(50, 50, 550, 400)
    page1.insert_text(text_rect1.tl, content1, fontsize=11, )
    
    # Page 2
    page2 = doc.new_page()
    content2 = """This is the second page of the simple document.
It continues with more content that lacks clear structural headings.

Duis aute irure dolor in reprehenderit in voluptate velit esse
cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat
cupidatat non proident, sunt in culpa qui officia deserunt."""
    
    text_rect2 = fitz.Rect(50, 50, 550, 400)
    page2.insert_text(text_rect2.tl, content2, fontsize=11, )
    
    # Save the PDF
    output_path = "simple_document.pdf"
    doc.save(output_path)
    doc.close()
    
    return output_path

if __name__ == "__main__":
    print("Creating sample PDFs for testing...")
    
    # Create sample research paper
    research_paper = create_sample_research_paper()
    print(f"Created research paper: {research_paper}")
    
    # Create simple document
    simple_doc = create_simple_pdf()
    print(f"Created simple document: {simple_doc}")
    
    print("Sample PDFs created successfully!")
