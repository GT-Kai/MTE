cd test_lck/new_data

echo "Starting sequential data processing..."

python process_raw.py
python process_C1.py
python process_K4.py
python process_K5.py
python process_EC.py

echo "All data processing completed, starting summary..."
python summarize_all.py

echo "All tasks completed!"