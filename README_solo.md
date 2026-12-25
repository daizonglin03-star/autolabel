新增对应yaml（ai）
采集10s raw data
mkdir -p data/if_coconut_water/raw_videos
python tools/capture_d435_video.py \
  --output-dir data/if_coconut_water/raw_videos \
  --sku-name if_coconut_water \
  --count 7 \
  --duration 10 \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --preview-width 1280
  
  