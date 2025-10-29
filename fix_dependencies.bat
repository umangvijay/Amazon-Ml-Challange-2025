@echo off
echo ============================================
echo Fixing Package Dependencies
echo ============================================
echo.

echo Step 1: Upgrading huggingface-hub...
pip install --upgrade huggingface-hub>=0.23.0

echo.
echo Step 2: Upgrading sentence-transformers...
pip install --upgrade sentence-transformers>=2.7.0

echo.
echo Step 3: Verifying installation...
python -c "from sentence_transformers import SentenceTransformer; print('✓ sentence-transformers is working!')"

echo.
echo ============================================
echo Fix Complete!
echo ============================================
echo You can now run: python latest_complete_ml_pipeline.py
pause
