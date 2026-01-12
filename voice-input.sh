#!/bin/bash
# 语音输入工具 - 配合 niri 快捷键使用
# 用法: voice-input.sh [start|stop|toggle]

set -e

API_URL="http://127.0.0.1:5000"
AUDIO_FILE="/tmp/voice-input-recording.wav"
PID_FILE="/tmp/voice-input.pid"
LOCK_FILE="/tmp/voice-input.lock"

notify() {
    notify-send -t 2000 "语音输入" "$1" 2>/dev/null || true
}

start_recording() {
    if [ -f "$PID_FILE" ]; then
        notify "已在录音中..."
        return 1
    fi
    
    # 检查服务是否可用
    if ! curl -s "$API_URL/health" > /dev/null 2>&1; then
        notify "错误: Guoguo 服务未运行"
        return 1
    fi
    
    rm -f "$AUDIO_FILE"
    pw-record "$AUDIO_FILE" &
    echo $! > "$PID_FILE"
    notify "🎤 开始录音..."
}

stop_recording() {
    if [ ! -f "$PID_FILE" ]; then
        notify "未在录音"
        return 1
    fi
    
    # 停止录音
    kill "$(cat "$PID_FILE")" 2>/dev/null || true
    rm -f "$PID_FILE"
    sleep 0.3
    
    if [ ! -f "$AUDIO_FILE" ]; then
        notify "错误: 录音文件不存在"
        return 1
    fi
    
    notify "识别中..."
    
    
    # 调用 API 转录
    RESULT=$(curl -s -X POST "$API_URL/transcribe" -F "audio=@$AUDIO_FILE" -F "use_vad=true" -F "use_punc=true")
    SUCCESS=$(echo "$RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('success', False))" 2>/dev/null)
    
    if [ "$SUCCESS" == "True" ]; then
        TEXT=$(echo "$RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('text', ''))" 2>/dev/null)
        if [ -n "$TEXT" ]; then
            # 保存原剪贴板内容
            OLD_CLIP=$(wl-paste 2>/dev/null || echo "")
            
            # 复制识别文字到剪贴板
            echo -n "$TEXT" | wl-copy
            
            # 根据窗口类型选择粘贴快捷键
            APP_ID=$(niri msg -j focused-window 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('app_id', ''))" 2>/dev/null || echo "")
            
            case "$APP_ID" in
                foot|kitty|alacritty|ghostty|wezterm|terminator|gnome-terminal|konsole|xfce4-terminal)
                    ydotool key 29:1 42:1 47:1 47:0 42:0 29:0  # Ctrl+Shift+V
                    ;;
                *)
                    ydotool key 29:1 47:1 47:0 29:0  # Ctrl+V
                    ;;
            esac
            
            # 恢复原剪贴板内容
            sleep 0.1
            if [ -n "$OLD_CLIP" ]; then
                echo -n "$OLD_CLIP" | wl-copy
            fi
            
            notify "✓ $TEXT"
        else
            notify "未识别到语音"
        fi
    else
        ERROR=$(echo "$RESULT" | python3 -c "import sys,json; print(json.load(sys.stdin).get('error', 'Unknown'))" 2>/dev/null)
        notify "识别失败: $ERROR"
    fi
    
    rm -f "$AUDIO_FILE"
}

toggle() {
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        stop_recording
    else
        rm -f "$PID_FILE"
        start_recording
    fi
}

case "${1:-toggle}" in
    start)
        start_recording
        ;;
    stop)
        stop_recording
        ;;
    toggle)
        toggle
        ;;
    *)
        echo "用法: $0 [start|stop|toggle]"
        exit 1
        ;;
esac
