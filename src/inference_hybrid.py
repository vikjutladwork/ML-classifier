import cv2
import numpy as np
import pytesseract
from pathlib import Path
import re
from src.inference import InvoiceInference

# Configure Tesseract path (adjust if needed)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


class HybridInvoiceClassifier:
    """
    Hybrid Invoice Classifier combining Vision Model + OCR Text Analysis
    
    Best for trade finance documents where visual layout and text content both matter.
    """
    
    def __init__(self, config_path='config.yaml'):
        # Load trained vision model
        print("Loading vision model...")
        self.vision_classifier = InvoiceInference(config_path)
        print("✓ Vision model loaded")
        
        # Invoice keywords (multi-language support for trade finance)
        self.invoice_keywords = [
            # English
            'invoice', 'tax invoice', 'commercial invoice', 'proforma invoice',
            'invoice number', 'invoice no', 'invoice #', 'inv no', 'inv #',
            'amount due', 'total amount', 'balance due', 'payment due',
            'bill to', 'sold to', 'ship to', 'customer',
            'payment terms', 'due date',
            # Spanish
            'factura',
            # German
            'rechnung',
            # French
            'facture'
        ]
        
        self.non_invoice_keywords = [
            'purchase order', 'po number', 'po #', 'p.o.', 'requisition',
            'quotation', 'quote', 'estimate', 'proforma',
            'receipt', 'payment receipt', 'sales receipt',
            'packing list', 'packing slip', 'delivery note',
            'bill of lading', 'bol', 'shipping document',
            'delivery order', 'shipping note',
            'contract', 'agreement', 'statement'
        ]
        
        # Invoice number patterns (common formats)
        self.invoice_patterns = [
            r'inv[oice]*[\s#:\-]*\d+',              # INV-123, INVOICE 456
            r'invoice\s*n[o\.][\s:#\-]*\d+',        # Invoice No: 123
            r'factura\s*n[oº][\s.:-]*\d+',          # Factura No 123
            r'rechnung\s*nr[\s.:-]*\d+',            # Rechnung Nr. 123
            r'\d{4,}-\d{2,}',                       # 2024-001
            r'inv\s*#\s*\d+',                       # INV # 123
        ]
    
    def extract_text_from_image(self, image_path):
        """
        Extract text using OCR with preprocessing
        
        Args:
            image_path: Path to image file
            
        Returns:
            tuple: (original_text, lowercase_text)
        """
        try:
            # Read image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f" Warning: Could not read image {image_path}")
                return "", ""
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding for better OCR on varied quality
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # Run OCR
            text = pytesseract.image_to_string(thresh, lang='eng')
            text_lower = text.lower()
            
            return text, text_lower
        
        except Exception as e:
            print(f" OCR Error: {e}")
            return "", ""
    
    def analyze_text_features(self, text_lower):
        """
        Analyze text content for invoice indicators
        
        Args:
            text_lower: Lowercase text from OCR
            
        Returns:
            dict: Text analysis features and score
        """
        if not text_lower or len(text_lower.strip()) < 10:
            # Not enough text to analyze
            return {
                'has_invoice_keyword': False,
                'has_non_invoice_keyword': False,
                'has_invoice_number': False,
                'invoice_score': 0.5,  # Neutral score
                'matched_keywords': [],
                'warning': 'insufficient_text'
            }
        
        features = {
            'has_invoice_keyword': False,
            'has_non_invoice_keyword': False,
            'has_invoice_number': False,
            'invoice_score': 0.5,  # Start neutral
            'matched_keywords': []
        }
        
        # Check for invoice keywords
        invoice_count = 0
        for keyword in self.invoice_keywords:
            if keyword in text_lower:
                invoice_count += 1
                features['matched_keywords'].append(keyword)
                features['has_invoice_keyword'] = True
        
        # Check for non-invoice keywords
        non_invoice_count = 0
        for keyword in self.non_invoice_keywords:
            if keyword in text_lower:
                non_invoice_count += 1
                features['has_non_invoice_keyword'] = True
        
        # Check for invoice number patterns
        for pattern in self.invoice_patterns:
            if re.search(pattern, text_lower):
                features['has_invoice_number'] = True
                break
        
        # Calculate text-based score
        score = 0.5  # Start neutral
        
        # Boost for invoice keywords
        if invoice_count > 0:
            score += min(0.35, invoice_count * 0.12)  # Max +0.35
        
        # Boost for invoice number
        if features['has_invoice_number']:
            score += 0.20
        
        # Penalize for non-invoice keywords
        if non_invoice_count > 0:
            score -= (non_invoice_count * 0.20)
        
        # Clamp between 0 and 1
        features['invoice_score'] = max(0.0, min(1.0, score))
        
        return features
    
    def predict(self, image_path, vision_weight=0.6, text_weight=0.4, verbose=False):
        """
        Hybrid prediction combining vision and text analysis
        
        Args:
            image_path: Path to document image
            vision_weight: Weight for vision model (default 0.6)
            text_weight: Weight for text analysis (default 0.4)
            verbose: Print detailed analysis
            
        Returns:
            dict: Prediction result with scores and features
        """
        if verbose:
            print(f"\nAnalyzing: {Path(image_path).name}")
        
        # STEP 1: Vision Model Prediction
        if verbose:
            print("  → Running vision model...")
        vision_result = self.vision_classifier.predict_single(image_path)
        vision_score = vision_result['invoice_probability']
        if verbose:
            print(f"     Vision score: {vision_score:.4f}")
        
        # STEP 2: OCR Text Extraction
        if verbose:
            print("  → Extracting text (OCR)...")
        text, text_lower = self.extract_text_from_image(image_path)
        
        # STEP 3: Text Analysis
        if verbose:
            print("  → Analyzing text features...")
        text_features = self.analyze_text_features(text_lower)
        text_score = text_features['invoice_score']
        if verbose:
            print(f"     Text score: {text_score:.4f}")
            if text_features['matched_keywords']:
                print(f"     Keywords: {', '.join(text_features['matched_keywords'][:3])}")
        
        # STEP 4: Combine Scores
        final_score = (vision_weight * vision_score + text_weight * text_score)
        if verbose:
            print(f"  → Final score: {final_score:.4f}")
        
        # STEP 5: Determine Prediction
        threshold_high = 0.85
        threshold_medium = 0.65
        threshold_low = 0.40
        
        if final_score >= threshold_high:
            prediction = "invoice"
            confidence = "high"
        elif final_score >= threshold_medium:
            prediction = "invoice"
            confidence = "medium"
        elif final_score >= threshold_low:
            prediction = "uncertain"
            confidence = "low"
        else:
            prediction = "other"
            confidence = "high"
        
        # STEP 6: Override Logic (Strong Text Signals)
        # If text clearly indicates non-invoice, override vision
        if text_features['has_non_invoice_keyword'] and not text_features['has_invoice_keyword']:
            if verbose:
                print("  → Override: Strong non-invoice signal detected")
            prediction = "other"
            confidence = "high"
        
        # Compile result
        result = {
            'image_path': str(image_path),
            'prediction': prediction,
            'confidence': confidence,
            'final_score': final_score,
            'vision_score': vision_score,
            'text_score': text_score,
            'text_features': text_features,
            'weights_used': {
                'vision': vision_weight,
                'text': text_weight
            },
            'method': 'hybrid'
        }
        
        return result
    
    def predict_batch(self, image_paths, vision_weight=0.6, text_weight=0.4):
        """
        Predict on multiple images
        
        Args:
            image_paths: List of image paths
            vision_weight: Weight for vision model
            text_weight: Weight for text analysis
            
        Returns:
            list: List of prediction results
        """
        results = []
        print(f"\nProcessing {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"[{i}/{len(image_paths)}] {Path(image_path).name}", end=" ... ")
            result = self.predict(image_path, vision_weight, text_weight)
            print(f"{result['prediction']} ({result['confidence']})")
            results.append(result)
        
        # Summary
        predictions = [r['prediction'] for r in results]
        print(f"\n{'='*60}")
        print(f"BATCH SUMMARY")
        print(f"{'='*60}")
        print(f"Total: {len(results)}")
        print(f"  Invoices: {predictions.count('invoice')}")
        print(f"  Other: {predictions.count('other')}")
        print(f"  Uncertain: {predictions.count('uncertain')}")
        print(f"{'='*60}\n")
        
        return results


def main():
    """Command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Hybrid Invoice Classifier - Vision + OCR',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image
  python src/inference_hybrid.py --image invoice.png
  
  # Directory of images
  python src/inference_hybrid.py --directory test_images/
  
  # Adjust weights (more emphasis on text)
  python src/inference_hybrid.py --image invoice.png --vision-weight 0.5 --text-weight 0.5
  
  # Verbose output
  python src/inference_hybrid.py --image invoice.png --verbose
        """
    )
    
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--directory', type=str, help='Path to directory of images')
    parser.add_argument('--vision-weight', type=float, default=0.6, 
                       help='Weight for vision model (default: 0.6)')
    parser.add_argument('--text-weight', type=float, default=0.4,
                       help='Weight for text analysis (default: 0.4)')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed analysis')
    
    args = parser.parse_args()
    
    # Validate weights
    if abs((args.vision_weight + args.text_weight) - 1.0) > 0.01:
        print(" Warning: Weights don't sum to 1.0, normalizing...")
        total = args.vision_weight + args.text_weight
        args.vision_weight /= total
        args.text_weight /= total
    
    # Validate input
    if not args.image and not args.directory:
        parser.print_help()
        print("\n Warning: Must specify --image or --directory")
        return
    
    # Initialize classifier
    print("\n" + "="*60)
    print("HYBRID INVOICE CLASSIFIER")
    print("Vision Model + OCR Text Analysis")
    print("="*60)
    
    classifier = HybridInvoiceClassifier()
    
    # Process single image
    if args.image:
        result = classifier.predict(
            args.image, 
            args.vision_weight, 
            args.text_weight,
            verbose=args.verbose
        )
        
        # Print result
        print(f"\n{'='*60}")
        print(f"RESULT")
        print(f"{'='*60}")
        print(f"Document: {Path(args.image).name}")
        print(f"\nPREDICTION: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']}")
        print(f"Final Score: {result['final_score']:.4f}")
        
        print(f"\nScore Breakdown:")
        print(f"  Vision:  {result['vision_score']:.4f} ({args.vision_weight*100:.0f}% weight)")
        print(f"  Text:    {result['text_score']:.4f} ({args.text_weight*100:.0f}% weight)")
        
        if result['text_features']['matched_keywords']:
            print(f"\nInvoice Keywords Found:")
            for kw in result['text_features']['matched_keywords']:
                print(f"  • {kw}")
        
        if result['text_features'].get('warning'):
            print(f"\n Warning: {result['text_features']['warning']}")
        
        print(f"{'='*60}\n")
    
    # Process directory
    elif args.directory:
        directory = Path(args.directory)
        if not directory.exists():
            print(f" Warning: Directory not found: {directory}")
            return
        
        # Get all images
        image_paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
            image_paths.extend(directory.glob(ext))
        
        if not image_paths:
            print(f" Warning: No images found in {directory}")
            return
        
        results = classifier.predict_batch(
            image_paths,
            args.vision_weight,
            args.text_weight
        )
        
        # Save results
        import json
        output_file = 'results/hybrid_predictions.json'
        Path(output_file).parent.mkdir(exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Detailed results saved to: {output_file}")


if __name__ == "__main__":
    main()