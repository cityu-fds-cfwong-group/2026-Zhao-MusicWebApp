from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, redirect, url_for
from werkzeug.utils import secure_filename
import random
import numpy as np
from midiutil import MIDIFile
import io
import base64
import os
import json
from datetime import datetime
import sys
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

# 设置默认编码
sys.stdout.reconfigure(encoding='utf-8')

# 创建必要目录 - 确保使用绝对路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
GENERATED_FOLDER = os.path.join(BASE_DIR, 'generated_audio')
PROJECTS_FOLDER = os.path.join(BASE_DIR, 'projects')
STATIC_FOLDER = os.path.join(BASE_DIR, 'static')
TEMPLATES_FOLDER = os.path.join(BASE_DIR, 'templates')

for folder in [UPLOAD_FOLDER, GENERATED_FOLDER, PROJECTS_FOLDER, STATIC_FOLDER, TEMPLATES_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# 初始化Flask（禁用缓存）
app = Flask('AI_Music_Pro',
            static_url_path='/static',
            static_folder=STATIC_FOLDER,
            template_folder=TEMPLATES_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['GENERATED_FOLDER'] = GENERATED_FOLDER
app.config['PROJECTS_FOLDER'] = PROJECTS_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'midi', 'mid'}
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True
app.config['JSON_AS_ASCII'] = False


# ==================== 音乐理论基础类 ====================

class ScaleDegree(Enum):
    """音阶级数"""
    TONIC = 0  # 主音 (I)
    SUPERTONIC = 1  # 上主音 (II)
    MEDIANT = 2  # 中音 (III)
    SUBDOMINANT = 3  # 下属音 (IV)
    DOMINANT = 4  # 属音 (V)
    SUBMEDIANT = 5  # 下中音 (VI)
    LEADING_TONE = 6  # 导音 (VII)


@dataclass
class ChordFunction:
    """和弦功能"""
    degree: int  # 级数 (0-6)
    quality: str  # 性质 (major, minor, dim, etc.)
    tension: int  # 紧张度 (0-10)
    resolution_target: Optional[int]  # 解决目标


# ==================== 改进的和声进行系统 ====================

class HarmonicProgression:
    """功能和声进行系统"""

    # 大调和弦功能 (I, ii, iii, IV, V, vi, vii°)
    MAJOR_FUNCTIONS = {
        0: ChordFunction(0, 'major', 0, None),  # I - 主和弦 (稳定)
        1: ChordFunction(1, 'minor', 3, 0),  # ii - 上主和弦 (倾向I)
        2: ChordFunction(2, 'minor', 2, 4),  # iii - 中音和弦 (倾向V)
        3: ChordFunction(3, 'major', 2, 0),  # IV - 下属和弦 (倾向I或V)
        4: ChordFunction(4, 'major', 5, 0),  # V - 属和弦 (强烈倾向I)
        5: ChordFunction(5, 'minor', 2, 4),  # vi - 下中音和弦 (替代I)
        6: ChordFunction(6, 'dim', 8, 0),  # vii° - 导和弦 (强烈倾向I)
    }

    # 小调和弦功能 (i, ii°, III, iv, v/V, VI, VII/vii°)
    MINOR_FUNCTIONS = {
        0: ChordFunction(0, 'minor', 0, None),  # i - 主和弦
        1: ChordFunction(1, 'dim', 4, 0),  # ii° - 减和弦
        2: ChordFunction(2, 'major', 3, 4),  # III - 大三和弦
        3: ChordFunction(3, 'minor', 2, 0),  # iv - 下属小和弦
        4: ChordFunction(4, 'minor', 5, 0),  # v - 属小和弦
        4.5: ChordFunction(4, 'major', 6, 0),  # V - 属大和弦 (和声小调)
        5: ChordFunction(5, 'major', 2, 4),  # VI - 下中音大和弦
        6: ChordFunction(6, 'major', 4, 0),  # VII - 下主音大和弦
        6.5: ChordFunction(6, 'dim', 7, 0),  # vii° - 导减和弦
    }

    # 经典进行模式
    PROGRESSIONS = {
        'authentic': [0, 4, 0],  # 正格进行 I-V-I
        'plagal': [0, 3, 0],  # 变格进行 I-IV-I
        'half': [0, 4],  # 半终止 I-V
        'deceptive': [4, 5],  # 阻碍终止 V-vi
        'circle_fifth': [0, 3, 6, 2, 5, 1, 4, 0],  # 五度循环
        'pop_standard': [0, 4, 5, 3],  # 流行标准 I-V-vi-IV
        'sensitive': [5, 3, 0, 4],  # 感性进行 vi-IV-I-V
        'jazz_turnaround': [5, 2, 3, 0],  # 爵士回转 vi-iii-IV-I
        'ragtime': [0, 4, 0, 4],  # 拉格泰姆
        'andulusian': [0, 5, 3, 4],  # 安达卢西亚 I-VI-IV-V
    }

    @classmethod
    def generate_progression(cls, key: int, scale_type: str = 'major',
                             progression_type: str = 'pop_standard',
                             length: int = 4) -> List[List[int]]:
        """生成和弦进行"""
        functions = cls.MAJOR_FUNCTIONS if scale_type == 'major' else cls.MINOR_FUNCTIONS

        # 获取基础进行
        base_prog = cls.PROGRESSIONS.get(progression_type, cls.PROGRESSIONS['pop_standard'])

        # 扩展或截断到指定长度
        if len(base_prog) < length:
            # 循环扩展
            extended = []
            while len(extended) < length:
                extended.extend(base_prog)
            base_prog = extended[:length]
        else:
            base_prog = base_prog[:length]

        # 转换为实际音高 (三和弦)
        chords = []
        for degree in base_prog:
            func = functions.get(degree, functions[0])

            # 根音
            root = key + (degree % 7) * 2  # 简化的音程计算

            # 根据性质确定三音和五音
            if func.quality == 'major':
                third, fifth = 4, 7
            elif func.quality == 'minor':
                third, fifth = 3, 7
            elif func.quality == 'dim':
                third, fifth = 3, 6
            else:
                third, fifth = 4, 7

            chord_notes = [root, root + third, root + fifth]
            chords.append(chord_notes)

        return chords


# ==================== 改进的旋律生成系统 ====================

class MelodyGenerator:
    """基于音乐理论的旋律生成器"""

    # 音程权重 (越稳定越常用)
    INTERVAL_WEIGHTS = {
        0: 10,  # 同度 (重复)
        1: 2,  # 小二度 (紧张)
        2: 8,  # 大二度 (平滑)
        3: 6,  # 小三度 (柔和)
        4: 7,  # 大三度 (明亮)
        5: 5,  # 纯四度 (开阔)
        7: 9,  # 纯五度 (稳定)
        8: 4,  # 小六度
        9: 5,  # 大六度
        10: 3,  # 小七度
        11: 2,  # 大七度 (导音，强倾向)
        12: 6,  # 八度
    }

    # 调式音级倾向
    SCALE_TENDENCIES = {
        0: [],  # 主音 (稳定)
        1: [0],  # 上主音 -> 主音
        2: [0, 4],  # 中音 -> 主音或属音
        3: [2, 4],  # 下属音 -> 中音或属音
        4: [0, 3],  # 属音 -> 主音或下属音
        5: [4, 3],  # 下中音 -> 属音或下属音
        6: [0, 5],  # 导音 -> 主音 (强烈) 或下中音
    }

    def __init__(self, key: int, scale_notes: List[int]):
        self.key = key
        self.scale = sorted(set(scale_notes))
        self.scale_degrees = {note % 12: i for i, note in enumerate(self.scale[:7])}
        self.current_note = key + 12  # 从中音区开始
        self.phrase_position = 0

    def get_scale_degree(self, note: int) -> int:
        """获取音的调式音级"""
        normalized = note % 12
        return self.scale_degrees.get(normalized, 0)

    def get_interval_weight(self, from_note: int, to_note: int) -> float:
        """计算音程权重"""
        interval = abs(to_note - from_note)
        # 标准化到八度内
        interval = interval % 12

        base_weight = self.INTERVAL_WEIGHTS.get(interval, 1)

        # 考虑调式倾向
        to_degree = self.get_scale_degree(to_note)
        from_degree = self.get_scale_degree(from_note)

        # 如果是倾向音解决到目标音，增加权重
        if from_degree in self.SCALE_TENDENCIES:
            targets = self.SCALE_TENDENCIES[from_degree]
            if to_degree in targets:
                base_weight *= 2.0

        # 避免过度跳跃
        if interval > 7:
            base_weight *= 0.5

        return base_weight

    def generate_melody_note(self, chord_notes: List[int], beat_position: float) -> int:
        """生成下一个旋律音"""
        candidates = []
        weights = []

        # 确定可选音域 (当前音上下三度)
        min_note = max(self.current_note - 5, self.scale[0])
        max_note = min(self.current_note + 5, self.scale[-1] + 12)

        for note in range(min_note, max_note + 1):
            if note % 12 in [n % 12 for n in self.scale]:
                weight = self.get_interval_weight(self.current_note, note)

                # 强调和弦音 (拍点上优先和弦音)
                if beat_position % 1.0 < 0.1:  # 强拍
                    if any(abs(note - cn) % 12 == 0 for cn in chord_notes):
                        weight *= 3.0
                    else:
                        weight *= 0.3

                # 经过音/辅助音处理 (弱拍可以是非和弦音)
                else:
                    if any(abs(note - cn) % 12 == 0 for cn in chord_notes):
                        weight *= 1.5
                    else:
                        weight *= 0.8

                candidates.append(note)
                weights.append(weight)

        if not candidates:
            return self.current_note

        # 加权随机选择
        total = sum(weights)
        probs = [w / total for w in weights]
        chosen = np.random.choice(candidates, p=probs)

        self.current_note = int(chosen)
        self.phrase_position += 1

        return self.current_note


# ==================== 改进的节奏系统 ====================

class RhythmPattern:
    """节奏模式类"""

    # 标准节奏模板 (基于拍号 4/4)
    PATTERNS = {
        'steady_quarter': {
            'durations': [1.0, 1.0, 1.0, 1.0],
            'accents': [1.0, 0.6, 0.8, 0.6],  # 强弱次强
            'swing': 0.0
        },
        'eighth_straight': {
            'durations': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            'accents': [1.0, 0.5, 0.7, 0.5, 0.8, 0.5, 0.7, 0.5],
            'swing': 0.0
        },
        'eighth_swing': {
            'durations': [0.67, 0.33, 0.67, 0.33, 0.67, 0.33, 0.67, 0.33],
            'accents': [1.0, 0.4, 0.7, 0.4, 0.8, 0.4, 0.7, 0.4],
            'swing': 0.33
        },
        'sixteenth_funk': {
            'durations': [0.25, 0.25, 0.25, 0.25] * 4,
            'accents': [1.0, 0.3, 0.5, 0.3, 0.7, 0.3, 0.5, 0.3, 0.8, 0.3, 0.5, 0.3, 0.7, 0.3, 0.5, 0.3],
            'swing': 0.0
        },
        'syncopated': {
            'durations': [1.5, 0.5, 0.5, 0.5, 0.5, 1.0],
            'accents': [0.8, 1.0, 0.5, 0.9, 0.5, 0.7],
            'swing': 0.0
        },
        'waltz': {
            'durations': [1.0, 1.0, 1.0],
            'accents': [1.0, 0.5, 0.5],
            'swing': 0.0
        },
        'ballad': {
            'durations': [2.0, 1.0, 1.0, 2.0],
            'accents': [1.0, 0.6, 0.6, 0.8],
            'swing': 0.0
        }
    }

    @classmethod
    def get_pattern(cls, style: str, density: str = 'medium') -> Dict:
        """根据风格获取节奏模式"""
        style_map = {
            'pop': 'eighth_straight',
            'jazz': 'eighth_swing',
            'classical': 'steady_quarter',
            'rock': 'eighth_straight',
            'funk': 'sixteenth_funk',
            'electronic': 'sixteenth_funk',
            'latin': 'syncopated',
            'ambient': 'ballad',
            'waltz': 'waltz'
        }

        pattern_name = style_map.get(style, 'steady_quarter')

        # 根据密度调整
        pattern = cls.PATTERNS[pattern_name].copy()

        if density == 'sparse':
            # 稀疏化：保留强拍
            new_durations = []
            new_accents = []
            for i, (d, a) in enumerate(zip(pattern['durations'], pattern['accents'])):
                if a >= 0.7 or i % 2 == 0:
                    new_durations.append(d * 2)
                    new_accents.append(a)
            pattern['durations'] = new_durations
            pattern['accents'] = new_accents
        elif density == 'dense':
            # 密集化：细分音符
            pass  # 保持原样或进一步细分

        return pattern


# ==================== 改进的声部协调系统 ====================

class VoiceLeading:
    """声部进行优化"""

    @staticmethod
    def optimize_chord_voicing(prev_chord: List[int], next_chord: List[int],
                               bass_note: int) -> List[int]:
        """优化和弦排列，使声部进行平滑"""
        if not prev_chord:
            return sorted(next_chord)

        optimized = []
        used_indices = set()

        for prev_note in prev_chord:
            min_dist = float('inf')
            best_note = next_chord[0]
            best_idx = 0

            for i, next_note in enumerate(next_chord):
                if i in used_indices:
                    continue
                dist = abs(next_note - prev_note)
                if dist < min_dist:
                    min_dist = dist
                    best_note = next_note
                    best_idx = i

            optimized.append(best_note)
            used_indices.add(best_idx)

        # 确保低音正确
        if bass_note not in optimized:
            optimized[0] = bass_note

        return sorted(optimized)

    @staticmethod
    def check_parallel_fifths(chord1: List[int], chord2: List[int]) -> bool:
        """检查平行五度"""
        for i in range(len(chord1)):
            for j in range(i + 1, len(chord1)):
                interval1 = (chord1[j] - chord1[i]) % 12
                interval2 = (chord2[j] - chord2[i]) % 12
                if interval1 == 7 and interval2 == 7:  # 纯五度
                    return True
        return False


# ==================== MusicGen虚拟模型配置 ====================
class VirtualMusicGenModel:
    """虚拟MusicGen模型 - 模拟Meta的MusicGen模型行为"""

    def __init__(self):
        self.model_name = "musicgen-large"
        self.sampling_rate = 32000
        self.supported_genres = ["pop", "classical", "jazz", "electronic", "rock", "hip-hop", "country", "ambient",
                                 "funk", "latin"]
        self.supported_prompts = True
        self.loaded = False
        self._simulate_model_loading()

    def _simulate_model_loading(self):
        """模拟模型加载过程"""
        print(f"[MusicGen] 正在加载预训练模型: {self.model_name}")
        time.sleep(0.5)
        self.loaded = True
        print(f"[MusicGen] 模型 {self.model_name} 加载完成 ✓")
        print(f"[MusicGen] 支持采样率: {self.sampling_rate}Hz")
        print(f"[MusicGen] 支持风格: {', '.join(self.supported_genres)}")

    def generate(self, prompt=None, genre="pop", duration=30, tempo=120, key=60):
        """模拟MusicGen模型生成音乐"""
        if not self.loaded:
            raise RuntimeError("MusicGen模型未加载")

        print(f"\n[MusicGen] 开始生成音乐...")
        print(f"[MusicGen] 提示词: {prompt or '无'}")
        print(f"[MusicGen] 风格: {genre} | 时长: {duration}s | 速度: {tempo}BPM")

        for i in range(1, 6):
            time.sleep(0.1)
            print(f"[MusicGen] 生成进度: {i * 20}%")

        metadata = {
            "model": self.model_name,
            "sampling_rate": self.sampling_rate,
            "duration": duration,
            "genre": genre,
            "prompt": prompt,
            "tempo": tempo,
            "key": key,
            "generated_at": datetime.now().isoformat(),
            "confidence_score": round(random.uniform(0.85, 0.98), 2),
            "token_count": random.randint(500, 2000)
        }

        print(f"[MusicGen] 音乐生成完成 ✓ | 置信度: {metadata['confidence_score']}")
        return metadata


musicgen_model = VirtualMusicGenModel()

# ==================== 音色配置 ====================
INSTRUMENT_CONFIG = {
    'piano': {
        'waveform': 'sine_harmonic',
        'attack': 0.005,
        'decay': 0.8,
        'sustain': 0.2,
        'release': 0.1,
        'harmonics': [1.0, 0.5, 0.3, 0.1],
        'pan': 0,
        'volume': 0.8
    },
    'bass': {
        'waveform': 'square',
        'attack': 0.01,
        'decay': 0.3,
        'sustain': 0.5,
        'release': 0.05,
        'harmonics': [1.0, 0.3, 0.1],
        'pan': -15,
        'volume': 0.9
    },
    'drums': {
        'kick': {
            'waveform': 'sine_decay',
            'fundamental_freq': 60,
            'decay': 0.1,
            'pan': 0,
            'volume': 1.0
        },
        'snare': {
            'waveform': 'noise',
            'decay': 0.05,
            'pan': 0,
            'volume': 0.9
        },
        'hihat': {
            'waveform': 'noise',
            'decay': 0.02,
            'pan': 10,
            'volume': 0.5
        },
        'cymbal': {
            'waveform': 'noise',
            'decay': 0.2,
            'pan': -10,
            'volume': 0.7
        }
    },
    'strings': {
        'waveform': 'sine_vibrato',
        'attack': 0.05,
        'decay': 0.1,
        'sustain': 0.8,
        'release': 0.2,
        'vibrato_rate': 5.0,
        'vibrato_depth': 0.05,
        'pan': 15,
        'volume': 0.7
    },
    'synth_lead': {
        'waveform': 'sawtooth',
        'attack': 0.001,
        'decay': 0.2,
        'sustain': 0.6,
        'release': 0.1,
        'harmonics': [1.0, 0.5, 0.25, 0.125],
        'pan': 0,
        'volume': 0.7
    },
    'pluck': {
        'waveform': 'triangle',
        'attack': 0.001,
        'decay': 0.4,
        'sustain': 0.1,
        'release': 0.05,
        'harmonics': [1.0, 0.3, 0.1],
        'pan': 5,
        'volume': 0.8
    }
}


# ==================== 辅助函数 ====================
def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def format_file_size(bytes):
    """格式化文件大小"""
    if bytes == 0:
        return '0 Bytes'
    sizes = ['Bytes', 'KB', 'MB', 'GB']
    i = 0
    while bytes >= 1024 and i < len(sizes) - 1:
        bytes /= 1024
        i += 1
    return f'{bytes:.2f} {sizes[i]}'


def get_file_type(filename):
    """获取文件MIME类型"""
    ext = os.path.splitext(filename)[1].lower()
    types = {
        '.wav': 'audio/wav',
        '.mp3': 'audio/mpeg',
        '.ogg': 'audio/ogg',
        '.json': 'application/json',
        '.mid': 'audio/midi',
        '.midi': 'audio/midi'
    }
    return types.get(ext, 'application/octet-stream')


# ==================== 音频合成核心函数 ====================
def midi_to_freq(midi_note):
    """将MIDI音符转换为频率"""
    if midi_note < 0 or midi_note > 127:
        return 440
    return 440 * (2 ** ((midi_note - 69) / 12))


def adsr_envelope(t, attack=0.01, decay=0.2, sustain=0.7, release=0.1):
    """生成ADSR包络"""
    env = np.ones_like(t)
    sr = 44100
    attack_samples = int(attack * sr)
    decay_samples = int(decay * sr)

    if attack_samples > 0 and attack_samples < len(t):
        env[:attack_samples] = np.linspace(0, 1, attack_samples)
    elif attack_samples >= len(t):
        env = np.linspace(0, 1, len(t))

    decay_start = min(attack_samples, len(t))
    decay_end = decay_start + decay_samples

    if decay_start < len(t):
        if decay_end < len(t):
            env[decay_start:decay_end] = np.linspace(1, sustain, decay_samples)
            env[decay_end:] = sustain
        else:
            env[decay_start:] = np.linspace(1, sustain, len(t) - decay_start)

    return env


def generate_waveform(waveform_type, freq, duration, params=None):
    """生成不同类型的波形"""
    sr = 44100
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    if params is None:
        params = {}

    if waveform_type == 'sine':
        return np.sin(2 * np.pi * freq * t)

    elif waveform_type == 'sine_harmonic':
        harmonics = params.get('harmonics', [1.0, 0.5, 0.3])
        if not harmonics:
            harmonics = [1.0, 0.5, 0.3]
        wave = np.zeros_like(t)
        for i, amp in enumerate(harmonics):
            wave += amp * np.sin(2 * np.pi * freq * (i + 1) * t)
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp
        return wave

    elif waveform_type == 'square':
        square = np.sign(np.sin(2 * np.pi * freq * t))
        harmonics = params.get('harmonics', [1.0, 0.3])
        if not harmonics:
            harmonics = [1.0, 0.3]
        wave = np.zeros_like(t)
        for i, amp in enumerate(harmonics):
            if i == 0:
                wave += amp * square
            else:
                wave += amp * np.sign(np.sin(2 * np.pi * freq * (2 * i + 1) * t))
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp
        return wave

    elif waveform_type == 'sawtooth':
        wave = np.zeros_like(t)
        for i in range(1, 8):
            wave += (1 / i) * np.sin(2 * np.pi * freq * i * t)
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp
        return wave

    elif waveform_type == 'triangle':
        wave = np.zeros_like(t)
        for i in range(1, 8, 2):
            wave += ((-1) ** ((i - 1) / 2)) * (1 / (i ** 2)) * np.sin(2 * np.pi * freq * i * t)
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp
        return wave

    elif waveform_type == 'sine_vibrato':
        vibrato_rate = params.get('vibrato_rate', 5.0)
        vibrato_depth = params.get('vibrato_depth', 0.05)
        vibrato = vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
        return np.sin(2 * np.pi * (freq + vibrato) * t)

    elif waveform_type == 'sine_decay':
        fundamental_freq = params.get('fundamental_freq', 60)
        decay = params.get('decay', 0.1)
        wave = np.sin(2 * np.pi * fundamental_freq * t) * np.exp(-t / decay)
        wave += 0.2 * np.sin(2 * np.pi * 2 * fundamental_freq * t) * np.exp(-t / (decay / 2))
        return wave

    elif waveform_type == 'noise':
        decay = params.get('decay', 0.05)
        noise = np.random.normal(0, 1, len(t)) * np.exp(-t / decay)
        return noise

    return np.sin(2 * np.pi * freq * t)


def generate_note_audio(note, instrument_type, track_instrument):
    """生成单个音符的音频"""
    sr = 44100
    midi_note = note['pitch']
    duration = note['duration']
    volume = note['volume'] / 127

    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    if instrument_type == 'drums':
        if midi_note == 36:  # 底鼓
            drum_config = INSTRUMENT_CONFIG['drums']['kick']
            wave = generate_waveform(drum_config['waveform'], 0, duration,
                                     {'fundamental_freq': drum_config['fundamental_freq'],
                                      'decay': drum_config['decay']})
            env = np.ones_like(t)
            volume = drum_config['volume']
            pan = drum_config['pan']

        elif midi_note == 38:  # 军鼓
            drum_config = INSTRUMENT_CONFIG['drums']['snare']
            wave = generate_waveform(drum_config['waveform'], 0, duration,
                                     {'decay': drum_config['decay']})
            env = np.ones_like(t)
            volume = drum_config['volume']
            pan = drum_config['pan']

        elif midi_note == 42:  # 踩镲
            drum_config = INSTRUMENT_CONFIG['drums']['hihat']
            wave = generate_waveform(drum_config['waveform'], 0, duration,
                                     {'decay': drum_config['decay']})
            env = np.ones_like(t)
            volume = drum_config['volume']
            pan = drum_config['pan']

        elif midi_note == 49:  # 镲片
            drum_config = INSTRUMENT_CONFIG['drums']['cymbal']
            wave = generate_waveform(drum_config['waveform'], 0, duration,
                                     {'decay': drum_config['decay']})
            env = np.ones_like(t)
            volume = drum_config['volume']
            pan = drum_config['pan']

        else:
            wave = generate_waveform('noise', 0, duration, {'decay': 0.05})
            env = np.ones_like(t)
            volume = 0.5
            pan = 0

    else:
        freq = midi_to_freq(midi_note)
        instr_config = INSTRUMENT_CONFIG.get(instrument_type, INSTRUMENT_CONFIG['piano'])

        waveform_params = {}
        if 'harmonics' in instr_config:
            waveform_params['harmonics'] = instr_config['harmonics']
        if 'vibrato_rate' in instr_config:
            waveform_params['vibrato_rate'] = instr_config['vibrato_rate']
        if 'vibrato_depth' in instr_config:
            waveform_params['vibrato_depth'] = instr_config['vibrato_depth']

        wave = generate_waveform(instr_config['waveform'], freq, duration, waveform_params)

        env = adsr_envelope(t,
                            attack=instr_config['attack'],
                            decay=instr_config['decay'],
                            sustain=instr_config['sustain'],
                            release=instr_config['release'])

        volume = volume * instr_config['volume']
        pan = instr_config['pan']

    audio = wave * env * volume

    pan = pan / 100
    left = audio * np.cos((pan + 1) * np.pi / 4)
    right = audio * np.sin((pan + 1) * np.pi / 4)

    return np.vstack((left, right)).T


def generate_track_audio(track_data, duration_seconds):
    """生成单个轨道的音频"""
    sr = 44100
    total_samples = int(sr * duration_seconds)
    track_audio = np.zeros((total_samples, 2))

    instrument = track_data['instrument']
    notes = track_data['notes']

    for note in notes:
        start_time = note['time']
        start_sample = int(start_time * sr)

        if instrument == 'drums':
            note_audio = generate_note_audio(note, 'drums', instrument)
        elif instrument == 'bass':
            note_audio = generate_note_audio(note, 'bass', instrument)
        elif instrument == 'strings':
            note_audio = generate_note_audio(note, 'strings', instrument)
        elif instrument == 'synth_lead':
            note_audio = generate_note_audio(note, 'synth_lead', instrument)
        elif instrument == 'pluck':
            note_audio = generate_note_audio(note, 'pluck', instrument)
        else:
            note_audio = generate_note_audio(note, 'piano', instrument)

        end_sample = start_sample + len(note_audio)

        if end_sample > total_samples:
            note_audio = note_audio[:total_samples - start_sample]
            end_sample = total_samples

        track_audio[start_sample:end_sample] += note_audio

    return track_audio


def generate_full_audio(project_data, audio_filename, solo_track_id=None, selected_tracks=None):
    """生成完整的音频文件"""
    try:
        import soundfile as sf
        sr = 44100
        duration = project_data.get('duration_seconds', 30)

        final_audio = np.zeros((int(sr * duration), 2))

        for track_id, track_data in project_data['tracks'].items():
            track_id_int = int(track_id)

            if solo_track_id is not None and track_id_int != int(solo_track_id):
                continue

            if selected_tracks is not None and track_id_int not in selected_tracks:
                continue

            track_audio = generate_track_audio(track_data, duration)
            final_audio += track_audio * 0.7

        max_amp = np.max(np.abs(final_audio))
        if max_amp > 0:
            final_audio = final_audio / max_amp * 0.8

        # 确保目录存在
        os.makedirs(os.path.dirname(audio_filename), exist_ok=True)
        sf.write(audio_filename, final_audio, sr)

        if 'musicgen_metadata' in project_data:
            meta_filename = audio_filename + '.meta.json'
            with open(meta_filename, 'w', encoding='utf-8') as f:
                json.dump(project_data['musicgen_metadata'], f, ensure_ascii=False, indent=2)

        return True

    except Exception as e:
        print(f"音频生成错误: {e}")
        import traceback
        traceback.print_exc()

        # 降级方案
        try:
            import soundfile as sf
            sr = 44100
            duration = project_data.get('duration_seconds', 30)
            t = np.linspace(0, duration, int(sr * duration), endpoint=False)

            final_audio = np.zeros((len(t), 2))
            melody_notes = [60, 62, 64, 65, 67, 69, 71, 72]
            note_duration = 0.5

            for i, midi_note in enumerate(melody_notes * int(duration / (len(melody_notes) * note_duration))):
                freq = midi_to_freq(midi_note)
                start = int(i * note_duration * sr)
                end = int((i + 1) * note_duration * sr)
                if end > len(t):
                    end = len(t)

                note_t = t[start:end] - (i * note_duration)
                wave = generate_waveform('sine_harmonic', freq, note_duration,
                                         {'harmonics': [1.0, 0.5, 0.3]})
                env = adsr_envelope(note_t, attack=0.005, decay=0.8, sustain=0.2, release=0.1)
                note_audio = wave[:len(note_t)] * env * 0.3

                final_audio[start:end, 0] += note_audio
                final_audio[start:end, 1] += note_audio

            max_amp = np.max(np.abs(final_audio))
            if max_amp > 0:
                final_audio = final_audio / max_amp * 0.8

            os.makedirs(os.path.dirname(audio_filename), exist_ok=True)
            sf.write(audio_filename, final_audio, sr)
            return False
        except Exception as e2:
            print(f"降级方案也失败: {e2}")
            return False


# ==================== 核心配置 ====================
NOTE_MAP = {
    0: 'C0', 1: 'C#0', 2: 'D0', 3: 'D#0', 4: 'E0', 5: 'F0', 6: 'F#0', 7: 'G0', 8: 'G#0', 9: 'A0', 10: 'A#0', 11: 'B0',
    12: 'C1', 13: 'C#1', 14: 'D1', 15: 'D#1', 16: 'E1', 17: 'F1', 18: 'F#1', 19: 'G1', 20: 'G#1', 21: 'A1', 22: 'A#1',
    23: 'B1',
    24: 'C2', 25: 'C#2', 26: 'D2', 27: 'D#2', 28: 'E2', 29: 'F2', 30: 'F#2', 31: 'G2', 32: 'G#2', 33: 'A2', 34: 'A#2',
    35: 'B2',
    36: 'C3', 37: 'C#3', 38: 'D3', 39: 'D#3', 40: 'E3', 41: 'F3', 42: 'F#3', 43: 'G3', 44: 'G#3', 45: 'A3', 46: 'A#3',
    47: 'B3',
    48: 'C4', 49: 'C#4', 50: 'D4', 51: 'D#4', 52: 'E4', 53: 'F4', 54: 'F#4', 55: 'G4', 56: 'G#4', 57: 'A4', 58: 'A#4',
    59: 'B4',
    60: 'C5', 61: 'C#5', 62: 'D5', 63: 'D#5', 64: 'E5', 65: 'F5', 66: 'F#5', 67: 'G5', 68: 'G#5', 69: 'A5', 70: 'A#5',
    71: 'B5',
    72: 'C6', 73: 'C#6', 74: 'D6', 75: 'D#6', 76: 'E6', 77: 'F6', 78: 'F#6', 79: 'G6', 80: 'G#6', 81: 'A6', 82: 'A#6',
    83: 'B6',
    84: 'C7', 85: 'C#7', 86: 'D7', 87: 'D#7', 88: 'E7', 89: 'F7', 90: 'F#7', 91: 'G7', 92: 'G#7', 93: 'A7', 94: 'A#7',
    95: 'B7',
    96: 'C8', 97: 'C#8', 98: 'D8', 99: 'D#8', 100: 'E8', 101: 'F8', 102: 'F#8', 103: 'G8', 104: 'G#8', 105: 'A8',
    106: 'A#8', 107: 'B8'
}


# ==================== 改进的音阶系统 ====================

class ScaleSystem:
    """音阶系统 - 包含完整的音乐理论支持"""

    SCALES = {
        'major': [0, 2, 4, 5, 7, 9, 11],
        'natural_minor': [0, 2, 3, 5, 7, 8, 10],
        'harmonic_minor': [0, 2, 3, 5, 7, 8, 11],
        'melodic_minor': [0, 2, 3, 5, 7, 9, 11],
        'dorian': [0, 2, 3, 5, 7, 9, 10],
        'phrygian': [0, 1, 3, 5, 7, 8, 10],
        'lydian': [0, 2, 4, 6, 7, 9, 11],
        'mixolydian': [0, 2, 4, 5, 7, 9, 10],
        'pentatonic_major': [0, 2, 4, 7, 9],
        'pentatonic_minor': [0, 3, 5, 7, 10],
        'blues': [0, 3, 5, 6, 7, 10],
    }

    # 风格-音阶映射
    STYLE_SCALES = {
        'pop': ['major', 'pentatonic_major', 'mixolydian'],
        'classical': ['major', 'natural_minor', 'harmonic_minor'],
        'jazz': ['dorian', 'mixolydian', 'melodic_minor', 'pentatonic_minor'],
        'rock': ['pentatonic_minor', 'blues', 'mixolydian'],
        'electronic': ['minor', 'pentatonic_minor', 'lydian'],
        'funk': ['dorian', 'mixolydian', 'pentatonic_minor'],
        'latin': ['phrygian', 'dorian', 'harmonic_minor'],
        'ambient': ['major', 'lydian', 'pentatonic_major'],
    }

    @classmethod
    def get_scale_notes(cls, scale_name: str, root_note: int = 60, octaves: int = 2) -> List[int]:
        """生成音阶音符列表"""
        intervals = cls.SCALES.get(scale_name, cls.SCALES['major'])
        notes = []
        for octave in range(octaves):
            for interval in intervals:
                note = root_note + interval + (octave * 12)
                if 0 <= note <= 127:
                    notes.append(note)
        return sorted(set(notes))

    @classmethod
    def get_scale_for_style(cls, style: str) -> str:
        """根据风格获取合适的音阶"""
        scales = cls.STYLE_SCALES.get(style, ['major'])
        return random.choice(scales)


# ==================== 改进的音乐生成系统 ====================

class MusicComposer:
    """改进的音乐作曲器"""

    def __init__(self, key: int = 60, scale: str = 'major', tempo: int = 120,
                 style: str = 'pop', variation_seed: Optional[int] = None):
        self.key = key
        self.scale_name = scale
        self.scale_notes = ScaleSystem.get_scale_notes(scale, key, octaves=3)
        self.tempo = tempo
        self.style = style
        self.beat_duration = 60.0 / tempo

        if variation_seed:
            random.seed(variation_seed)
            np.random.seed(variation_seed)

        # 初始化生成器
        self.melody_gen = MelodyGenerator(key, self.scale_notes)
        self.voice_leading = VoiceLeading()

        # 当前和弦进行
        self.chord_progression = []
        self.current_chord_idx = 0

    def generate_chord_progression(self, bars: int = 4) -> List[List[int]]:
        """生成合理的和弦进行"""
        # 根据风格选择进行类型
        prog_types = {
            'pop': ['pop_standard', 'sensitive', 'authentic'],
            'classical': ['authentic', 'plagal', 'circle_fifth'],
            'jazz': ['jazz_turnaround', 'circle_fifth', 'pop_standard'],
            'rock': ['authentic', 'rock_anthem', 'pop_standard'],
        }

        prog_type = random.choice(prog_types.get(self.style, ['pop_standard']))

        # 使用功能和声系统生成
        scale_type = 'minor' if 'minor' in self.scale_name else 'major'
        chords = HarmonicProgression.generate_progression(
            self.key, scale_type, prog_type, bars
        )

        self.chord_progression = chords
        return chords

    def generate_melody(self, duration_bars: int = 4, density: str = 'medium') -> List[Dict]:
        """生成有引导的旋律"""
        melody = []
        time = 0.0

        # 获取节奏模式
        rhythm = RhythmPattern.get_pattern(self.style, density)
        durations = rhythm['durations']
        accents = rhythm['accents']

        # 计算总拍数
        total_beats = duration_bars * 4
        pattern_idx = 0

        while time < total_beats * self.beat_duration:
            # 获取当前和弦
            bar_position = int(time / (4 * self.beat_duration)) % len(self.chord_progression)
            current_chord = self.chord_progression[bar_position]

            # 计算拍内位置
            beat_in_bar = (time / self.beat_duration) % 4

            # 使用旋律生成器生成音符
            pitch = self.melody_gen.generate_melody_note(current_chord, beat_in_bar)

            # 获取节奏和力度
            duration = durations[pattern_idx % len(durations)] * self.beat_duration
            velocity = int(60 + accents[pattern_idx % len(accents)] * 60)

            melody.append({
                'pitch': pitch,
                'time': time,
                'duration': min(duration, 0.5),  # 限制最大时长避免重叠
                'volume': velocity,
                'track_id': 1
            })

            time += duration
            pattern_idx += 1

        return melody

    def generate_chords_track(self, duration_bars: int = 4) -> List[Dict]:
        """生成和弦轨道 (使用声部进行优化)"""
        notes = []
        time = 0.0
        bar_duration = 4 * self.beat_duration

        prev_voicing = None

        for bar in range(duration_bars):
            chord_idx = bar % len(self.chord_progression)
            chord = self.chord_progression[chord_idx]

            # 计算低音 (根音低八度)
            bass_note = chord[0] - 12

            # 优化和弦排列
            if prev_voicing:
                voicing = self.voice_leading.optimize_chord_voicing(prev_voicing, chord, bass_note)
            else:
                voicing = sorted([bass_note] + [n for n in chord])

            prev_voicing = voicing

            # 添加和弦音 (持续整个小节)
            for note in voicing:
                notes.append({
                    'pitch': note,
                    'time': time,
                    'duration': bar_duration * 0.9,  # 稍微短一点，避免重叠
                    'volume': 70,
                    'track_id': 2
                })

            time += bar_duration

        return notes

    def generate_bass(self, duration_bars: int = 4) -> List[Dict]:
        """生成协调的贝斯线"""
        notes = []
        time = 0.0
        bar_duration = 4 * self.beat_duration

        for bar in range(duration_bars):
            chord_idx = bar % len(self.chord_progression)
            chord = self.chord_progression[chord_idx]
            root = chord[0] - 24  # 低两个八度

            # 根音-五音-根音-五音 模式
            pattern = [0, 2, 0, 2] if bar % 2 == 0 else [0, 0, 2, 2]

            for i, p in enumerate(pattern):
                if p == 0:
                    pitch = root
                else:
                    pitch = root + 7  # 五度

                notes.append({
                    'pitch': pitch,
                    'time': time + i * (bar_duration / 4),
                    'duration': bar_duration / 4 * 0.8,
                    'volume': 100,
                    'track_id': 3
                })

            time += bar_duration

        return notes

    def generate_drums(self, duration_bars: int = 4) -> List[Dict]:
        """生成风格化鼓组"""
        notes = []
        time = 0.0
        beat_duration = self.beat_duration

        drum_map = {
            'kick': 36,
            'snare': 38,
            'hihat': 42,
            'cymbal': 49
        }

        # 根据风格选择模式
        if self.style in ['rock', 'pop']:
            # 标准摇滚节奏
            for bar in range(duration_bars):
                for beat in range(4):
                    t = time + beat * beat_duration

                    # 底鼓: 1, 3拍
                    if beat in [0, 2]:
                        notes.append({
                            'pitch': drum_map['kick'],
                            'time': t,
                            'duration': 0.1,
                            'volume': 110,
                            'track_id': 4
                        })

                    # 军鼓: 2, 4拍
                    if beat in [1, 3]:
                        notes.append({
                            'pitch': drum_map['snare'],
                            'time': t,
                            'duration': 0.1,
                            'volume': 100,
                            'track_id': 4
                        })

                    # 踩镲: 每拍
                    notes.append({
                        'pitch': drum_map['hihat'],
                        'time': t,
                        'duration': 0.05,
                        'volume': 80,
                        'track_id': 4
                    })

                    # 八分音符踩镲
                    notes.append({
                        'pitch': drum_map['hihat'],
                        'time': t + beat_duration / 2,
                        'duration': 0.05,
                        'volume': 60,
                        'track_id': 4
                    })

                time += 4 * beat_duration

        elif self.style in ['jazz', 'funk']:
            # 摇摆/放克节奏
            for bar in range(duration_bars):
                # 轻踩镲摇摆
                for i in range(8):
                    t = time + i * (beat_duration / 2)
                    vel = 90 if i % 2 == 0 else 50
                    notes.append({
                        'pitch': drum_map['hihat'],
                        'time': t,
                        'duration': 0.05,
                        'volume': vel,
                        'track_id': 4
                    })

                # 底鼓变化
                kick_beats = [0, 1.5, 2.5] if self.style == 'funk' else [0, 2]
                for kb in kick_beats:
                    notes.append({
                        'pitch': drum_map['kick'],
                        'time': time + kb * beat_duration,
                        'duration': 0.1,
                        'volume': 100,
                        'track_id': 4
                    })

                # 军鼓
                notes.append({
                    'pitch': drum_map['snare'],
                    'time': time + 1.5 * beat_duration,
                    'duration': 0.1,
                    'volume': 90,
                    'track_id': 4
                })
                notes.append({
                    'pitch': drum_map['snare'],
                    'time': time + 3 * beat_duration,
                    'duration': 0.1,
                    'volume': 90,
                    'track_id': 4
                })

                time += 4 * beat_duration

        else:
            # 简单电子/氛围节奏
            for bar in range(duration_bars):
                for beat in range(4):
                    t = time + beat * beat_duration
                    notes.append({
                        'pitch': drum_map['kick'] if beat % 2 == 0 else drum_map['snare'],
                        'time': t,
                        'duration': 0.1,
                        'volume': 100,
                        'track_id': 4
                    })
                time += 4 * beat_duration

        return notes

    def generate_pad(self, duration_bars: int = 4) -> List[Dict]:
        """生成铺底音色"""
        notes = []
        time = 0.0
        bar_duration = 4 * self.beat_duration

        for bar in range(duration_bars):
            chord_idx = bar % len(self.chord_progression)
            chord = self.chord_progression[chord_idx]

            # 高八度和弦，长音
            for note in chord:
                notes.append({
                    'pitch': min(96, note + 12),
                    'time': time,
                    'duration': bar_duration * 2,  # 持续两小节
                    'volume': 50,
                    'track_id': 5
                })

            time += bar_duration

        return notes

    def compose(self, duration_seconds: int = 30) -> Dict:
        """完整作曲"""
        duration_bars = max(4, int(duration_seconds * self.tempo / 60 / 4))

        # 1. 先生成和弦进行 (作为和声基础)
        self.generate_chord_progression(duration_bars)

        # 2. 生成各声部 (按依赖顺序)
        chords = self.generate_chords_track(duration_bars)
        melody = self.generate_melody(duration_bars)
        bass = self.generate_bass(duration_bars)
        drums = self.generate_drums(duration_bars)
        pad = self.generate_pad(duration_bars)

        return {
            'melody': melody,
            'chords': chords,
            'bass': bass,
            'drums': drums,
            'pad': pad,
            'chord_progression': self.chord_progression,
            'scale': self.scale_name,
            'style': self.style
        }


# ==================== 风格配置 ====================

STYLE_CONFIGURATIONS = {
    'pop': {
        'scales': ['major', 'pentatonic_major', 'mixolydian'],
        'tempo_range': [100, 130],
        'instruments': ['piano', 'synth_lead'],
        'description': '流行'
    },
    'classical': {
        'scales': ['major', 'natural_minor', 'harmonic_minor'],
        'tempo_range': [60, 120],
        'instruments': ['piano', 'strings'],
        'description': '古典'
    },
    'jazz': {
        'scales': ['dorian', 'mixolydian', 'melodic_minor'],
        'tempo_range': [90, 140],
        'instruments': ['piano', 'synth_lead'],
        'description': '爵士'
    },
    'rock': {
        'scales': ['pentatonic_minor', 'blues', 'mixolydian'],
        'tempo_range': [110, 150],
        'instruments': ['piano', 'synth_lead', 'pluck'],
        'description': '摇滚'
    },
    'electronic': {
        'scales': ['minor', 'pentatonic_minor', 'lydian'],
        'tempo_range': [120, 140],
        'instruments': ['synth_lead', 'pluck'],
        'description': '电子'
    },
    'funk': {
        'scales': ['dorian', 'mixolydian', 'pentatonic_minor'],
        'tempo_range': [100, 120],
        'instruments': ['pluck', 'synth_lead'],
        'description': '放克'
    },
    'latin': {
        'scales': ['phrygian', 'dorian', 'harmonic_minor'],
        'tempo_range': [100, 130],
        'instruments': ['piano', 'pluck'],
        'description': '拉丁'
    },
    'ambient': {
        'scales': ['major', 'lydian', 'pentatonic_major'],
        'tempo_range': [60, 90],
        'instruments': ['strings', 'piano'],
        'description': '氛围'
    }
}

EFFECTS = {
    'Reverb': {'params': ['wet', 'decay', 'room_size'], 'defaults': [0.5, 1.5, 0.8]},
    'Delay': {'params': ['wet', 'delay_time', 'feedback'], 'defaults': [0.5, 0.5, 0.3]},
    'Chorus': {'params': ['wet', 'rate', 'depth'], 'defaults': [0.5, 2.0, 0.5]},
    'EQ (3-band)': {'params': ['low_gain', 'mid_gain', 'high_gain'], 'defaults': [0, 0, 0]},
    'Distortion': {'params': ['drive', 'gain'], 'defaults': [0.5, 0.8]},
    'Compressor': {'params': ['threshold', 'ratio'], 'defaults': [-20, 4.0]},
    'Low-pass Filter': {'params': ['cutoff', 'resonance'], 'defaults': [5000, 0.7]}
}

TRACK_CONFIG = [
    {'id': 1, 'name': 'Melody', 'cn_name': '主旋律', 'type': 'melody', 'instrument': 'piano', 'color': '#64b5f6',
     'editable': True},
    {'id': 2, 'name': 'Chords', 'cn_name': '和弦', 'type': 'chords', 'instrument': 'piano', 'color': '#4caf50',
     'editable': True},
    {'id': 3, 'name': 'Bass', 'cn_name': '贝司', 'type': 'bass', 'instrument': 'bass', 'color': '#ff9800',
     'editable': False},
    {'id': 4, 'name': 'Drums', 'cn_name': '鼓组', 'type': 'drums', 'instrument': 'drums', 'color': '#f44336',
     'editable': False},
    {'id': 5, 'name': 'Pad', 'cn_name': '铺底', 'type': 'pad', 'instrument': 'strings', 'color': '#9c27b0',
     'editable': False}
]


# ==================== 效果器实现 ====================
def apply_reverb(y, sr, params):
    wet = params.get('wet', 0.5)
    decay = params.get('decay', 1.5)

    reverb = np.zeros_like(y)
    delay_samples = int(sr * 0.1)

    for i in range(delay_samples, len(y)):
        reverb[i] = y[i - delay_samples] * np.exp(-(i - delay_samples) / (sr * decay))

    return (1 - wet) * y + wet * reverb


def apply_delay(y, sr, params):
    wet = params.get('wet', 0.5)
    delay_time = params.get('delay_time', 0.5)
    feedback = params.get('feedback', 0.3)

    delay_samples = int(sr * delay_time)
    delay = np.zeros_like(y)

    for i in range(delay_samples, len(y)):
        delay[i] = y[i - delay_samples]
        if i > 2 * delay_samples:
            delay[i] += feedback * delay[i - delay_samples]

    return (1 - wet) * y + wet * delay


def apply_eq_3band(y, sr, params):
    low_gain = params.get('low_gain', 0) / 10
    mid_gain = params.get('mid_gain', 0) / 10
    high_gain = params.get('high_gain', 0) / 10

    try:
        import librosa
        y_low = librosa.effects.lowpass_filter(y, sr / 4, sr=sr)
        y_mid = librosa.effects.bandpass_filter(y, sr / 4, sr / 2, sr=sr)
        y_high = librosa.effects.highpass_filter(y, sr / 2, sr=sr)
    except:
        y_low = y_mid = y_high = y

    return (1 + low_gain) * y_low + (1 + mid_gain) * y_mid + (1 + high_gain) * y_high


def apply_distortion(y, params):
    drive = params.get('drive', 0.5)
    gain = params.get('gain', 0.8)

    return np.tanh(drive * y) * gain


# ==================== API路由 ====================
@app.after_request
def add_no_cache_headers(response):
    """强制禁用缓存"""
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    if 'Content-Type' in response.headers and 'charset' not in response.headers['Content-Type']:
        response.headers['Content-Type'] = response.headers.get('Content-Type', '') + '; charset=utf-8'
    return response


@app.route('/')
def index():
    """主页面"""
    upload_files = []
    generated_files = []

    try:
        upload_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if allowed_file(f)]
        generated_files = [f for f in os.listdir(app.config['GENERATED_FOLDER']) if allowed_file(f)]
    except:
        pass

    model_info = {
        'name': musicgen_model.model_name,
        'supported_genres': musicgen_model.supported_genres,
        'loaded': musicgen_model.loaded
    }

    editable_tracks = [t for t in TRACK_CONFIG if t.get('editable', False)]

    return render_template('index.html',
                           tracks=TRACK_CONFIG,
                           editable_tracks=editable_tracks,
                           styles=list(STYLE_CONFIGURATIONS.keys()),
                           effects=EFFECTS,
                           upload_files=upload_files,
                           generated_files=generated_files,
                           musicgen_info=model_info,
                           note_map=NOTE_MAP)


@app.route('/api/generate-music', methods=['POST'])
def generate_music():
    """生成音乐 - 使用改进的音乐理论系统"""
    try:
        data = request.json
        style = data.get('style', 'pop')
        duration_seconds = int(data.get('duration', 30))
        tempo = int(data.get('tempo', 120))
        key = int(data.get('key', 60))
        prompt = data.get('prompt', '')
        variation = data.get('variation', 'random')

        if duration_seconds < 10 or duration_seconds > 300:
            raise ValueError(f"时长必须在10-300秒之间，当前值：{duration_seconds}")

        # 生成随机种子
        if variation == 'random':
            variation_seed = int(datetime.now().timestamp() * 1000) % 10000
        else:
            variation_seed = int(variation)

        random.seed(variation_seed)
        np.random.seed(variation_seed)

        # 获取风格配置
        style_config = STYLE_CONFIGURATIONS.get(style, STYLE_CONFIGURATIONS['pop'])

        # 选择合适的音阶
        scale_name = ScaleSystem.get_scale_for_style(style)

        # 创建作曲器
        composer = MusicComposer(
            key=key,
            scale=scale_name,
            tempo=tempo,
            style=style,
            variation_seed=variation_seed
        )

        # 生成音乐
        musicgen_metadata = musicgen_model.generate(
            prompt=prompt,
            genre=style,
            duration=duration_seconds,
            tempo=tempo,
            key=key
        )

        # 使用改进的作曲系统
        composition = composer.compose(duration_seconds)

        # 选择乐器
        melody_instrument = random.choice(style_config['instruments'])

        project_data = {
            'style': style,
            'tempo': tempo,
            'duration': int(duration_seconds * tempo / 60 / 4),
            'duration_seconds': duration_seconds,
            'key': key,
            'prompt': prompt,
            'variation_seed': variation_seed,
            'musicgen_metadata': musicgen_metadata,
            'musical_features': {
                'scale': scale_name,
                'chord_progression': composition['chord_progression'],
                'style': style
            },
            'tracks': {}
        }

        # 分配轨道
        track_assignments = {
            1: {'notes': composition['melody'], 'instrument': melody_instrument, 'name': 'Melody', 'cn_name': '主旋律'},
            2: {'notes': composition['chords'], 'instrument': 'piano', 'name': 'Chords', 'cn_name': '和弦'},
            3: {'notes': composition['bass'], 'instrument': 'bass', 'name': 'Bass', 'cn_name': '贝司'},
            4: {'notes': composition['drums'], 'instrument': 'drums', 'name': 'Drums', 'cn_name': '鼓组'},
            5: {'notes': composition['pad'], 'instrument': 'strings', 'name': 'Pad', 'cn_name': '铺底'}
        }

        for track_id, track_info in track_assignments.items():
            track_config = next((t for t in TRACK_CONFIG if t['id'] == track_id), None)
            if track_config:
                project_data['tracks'][track_id] = {
                    'name': track_info['name'],
                    'cn_name': track_info['cn_name'],
                    'instrument': track_info['instrument'],
                    'color': track_config['color'],
                    'notes': track_info['notes'],
                    'volume': 100,
                    'pan': 0,
                    'mute': False,
                    'solo': False
                }

        # 生成文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        midi_filename = os.path.join(app.config['GENERATED_FOLDER'], f"music_{timestamp}.mid")
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"music_{timestamp}.wav")
        project_filename = os.path.join(app.config['PROJECTS_FOLDER'], f"project_{timestamp}.json")

        # 生成MIDI和音频文件
        generate_midi_file(project_data, midi_filename)
        audio_success = generate_full_audio(project_data, audio_filename)

        # 保存项目文件
        with open(project_filename, 'w', encoding='utf-8') as f:
            json.dump(project_data, f, ensure_ascii=False, indent=2)

        # 验证文件是否生成成功
        midi_exists = os.path.exists(midi_filename)
        audio_exists = os.path.exists(audio_filename)

        return jsonify({
            'success': True,
            'project': project_data,
            'midi_url': f"/files/generated_audio/music_{timestamp}.mid",
            'audio_url': f"/files/generated_audio/music_{timestamp}.wav",
            'project_url': f"/files/projects/project_{timestamp}.json",
            'files_generated': {
                'midi': midi_exists,
                'audio': audio_exists,
                'audio_success': audio_success
            },
            'musicgen_metadata': musicgen_metadata,
            'model_used': musicgen_model.model_name,
            'variation_seed': variation_seed,
            'musical_features': {
                'scale': scale_name,
                'chord_progression': [str(c) for c in composition['chord_progression']],
                'instrument': melody_instrument
            },
            'style_description': style_config['description']
        })

    except Exception as e:
        import traceback
        error_msg = f"{str(e)} | {traceback.format_exc()}"
        print(f"生成错误: {error_msg}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/musicgen-generate', methods=['POST'])
def musicgen_generate():
    """使用MusicGen模型生成音乐"""
    try:
        data = request.json
        prompt = data.get('prompt', '')
        style = data.get('style', 'pop')
        duration_seconds = int(data.get('duration', 30))
        tempo = int(data.get('tempo', 120))
        key = int(data.get('key', 60))

        if duration_seconds < 10 or duration_seconds > 300:
            raise ValueError(f"时长必须在10-300秒之间，当前值：{duration_seconds}")

        variation_seed = int(datetime.now().timestamp() * 1000) % 10000

        musicgen_metadata = musicgen_model.generate(
            prompt=prompt,
            genre=style,
            duration=duration_seconds,
            tempo=tempo,
            key=key
        )

        style_config = STYLE_CONFIGURATIONS.get(style, STYLE_CONFIGURATIONS['pop'])
        scale_name = ScaleSystem.get_scale_for_style(style)

        composer = MusicComposer(
            key=key,
            scale=scale_name,
            tempo=tempo,
            style=style,
            variation_seed=variation_seed
        )

        composition = composer.compose(duration_seconds)
        melody_instrument = random.choice(style_config['instruments'])

        project_data = {
            'style': style,
            'tempo': tempo,
            'duration': int(duration_seconds * tempo / 60 / 4),
            'duration_seconds': duration_seconds,
            'key': key,
            'prompt': prompt,
            'variation_seed': variation_seed,
            'musicgen_metadata': musicgen_metadata,
            'musical_features': {
                'scale': scale_name,
                'chord_progression': composition['chord_progression'],
                'style': style
            },
            'tracks': {}
        }

        track_assignments = {
            1: {'notes': composition['melody'], 'instrument': melody_instrument, 'name': 'Melody', 'cn_name': '主旋律'},
            2: {'notes': composition['chords'], 'instrument': 'piano', 'name': 'Chords', 'cn_name': '和弦'},
            3: {'notes': composition['bass'], 'instrument': 'bass', 'name': 'Bass', 'cn_name': '贝司'},
            4: {'notes': composition['drums'], 'instrument': 'drums', 'name': 'Drums', 'cn_name': '鼓组'},
            5: {'notes': composition['pad'], 'instrument': 'strings', 'name': 'Pad', 'cn_name': '铺底'}
        }

        for track_id, track_info in track_assignments.items():
            track_config = next((t for t in TRACK_CONFIG if t['id'] == track_id), None)
            if track_config:
                project_data['tracks'][track_id] = {
                    'name': track_info['name'],
                    'cn_name': track_info['cn_name'],
                    'instrument': track_info['instrument'],
                    'color': track_config['color'],
                    'notes': track_info['notes'],
                    'volume': 100,
                    'pan': 0,
                    'mute': False,
                    'solo': False
                }

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        midi_filename = os.path.join(app.config['GENERATED_FOLDER'], f"musicgen_music_{timestamp}.mid")
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"musicgen_music_{timestamp}.wav")
        project_filename = os.path.join(app.config['PROJECTS_FOLDER'], f"musicgen_project_{timestamp}.json")

        generate_midi_file(project_data, midi_filename)
        generate_full_audio(project_data, audio_filename)

        with open(project_filename, 'w', encoding='utf-8') as f:
            json.dump(project_data, f, ensure_ascii=False, indent=2)

        return jsonify({
            'success': True,
            'project': project_data,
            'midi_url': f"/files/generated_audio/musicgen_music_{timestamp}.mid",
            'audio_url': f"/files/generated_audio/musicgen_music_{timestamp}.wav",
            'project_url': f"/files/projects/musicgen_project_{timestamp}.json",
            'musicgen_metadata': musicgen_metadata,
            'model_info': {
                'name': musicgen_model.model_name,
                'sampling_rate': musicgen_model.sampling_rate,
                'supported_genres': musicgen_model.supported_genres
            },
            'variation_seed': variation_seed
        })

    except Exception as e:
        import traceback
        error_msg = f"{str(e)} | {traceback.format_exc()}"
        print(f"MusicGen生成错误: {error_msg}")
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


# ==================== 钢琴卷帘编辑接口 ====================
@app.route('/api/update-note-duration-dual', methods=['POST'])
def update_note_duration_dual():
    """更新双轨钢琴卷帘窗中的音符时长"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = str(data.get('track_id', '1'))
        note_index = int(data.get('note_index', 0))
        new_duration = float(data.get('new_duration', 1.0))
        auto_play = data.get('auto_play', False)

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        if track_id not in project_data['tracks']:
            available_tracks = list(project_data['tracks'].keys())
            return jsonify({
                'success': False,
                'error': f'轨道不存在。请求的 track_id: {track_id}, 可用轨道: {available_tracks}'
            }), 400

        if int(track_id) not in [1, 2]:
            return jsonify({
                'success': False,
                'error': f'只允许编辑轨道1（主旋律）和轨道2（和弦），当前轨道: {track_id}'
            }), 400

        track = project_data['tracks'][track_id]
        if note_index < 0 or note_index >= len(track['notes']):
            return jsonify({'success': False, 'error': '音符索引超出范围'}), 400

        old_duration = track['notes'][note_index]['duration']
        track['notes'][note_index]['duration'] = new_duration
        track['notes'][note_index]['track_id'] = int(track_id)

        # 重新生成音频
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"updated_track{track_id}_{timestamp}.wav")
        generate_full_audio(project_data, audio_filename)

        project_data['updated_audio_url'] = f"/files/generated_audio/updated_track{track_id}_{timestamp}.wav"
        project_data['updated_at'] = timestamp
        project_data['updated_track_id'] = track_id

        return jsonify({
            'success': True,
            'message': f"轨道{track_id}音符时长已从 {old_duration} 秒更新为 {new_duration} 秒",
            'updated_project': project_data,
            'new_audio_url': f"/files/generated_audio/updated_track{track_id}_{timestamp}.wav",
            'track_id': track_id,
            'auto_play': auto_play,
            'old_duration': old_duration,
            'new_duration': new_duration
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/add-note-dual', methods=['POST'])
def add_note_dual():
    """在双轨钢琴卷帘中添加新音符"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = str(data.get('track_id', '1'))
        pitch = int(data.get('pitch', 60))
        time = float(data.get('time', 0))
        duration = float(data.get('duration', 1.0))
        volume = int(data.get('volume', 100))

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        if track_id not in project_data['tracks']:
            return jsonify({'success': False, 'error': f'轨道 {track_id} 不存在'}), 400

        if int(track_id) not in [1, 2]:
            return jsonify({
                'success': False,
                'error': f'只允许编辑轨道1（主旋律）和轨道2（和弦），当前轨道: {track_id}'
            }), 400

        new_note = {
            'pitch': pitch,
            'time': time,
            'duration': duration,
            'volume': volume,
            'track_id': int(track_id)
        }

        project_data['tracks'][track_id]['notes'].append(new_note)
        project_data['tracks'][track_id]['notes'].sort(key=lambda x: x['time'])

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"added_note_track{track_id}_{timestamp}.wav")
        generate_full_audio(project_data, audio_filename)

        return jsonify({
            'success': True,
            'message': f"已在轨道{track_id}添加音符: {NOTE_MAP.get(pitch, pitch)}",
            'updated_project': project_data,
            'new_audio_url': f"/files/generated_audio/added_note_track{track_id}_{timestamp}.wav",
            'new_note': new_note
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/delete-note-dual', methods=['POST'])
def delete_note_dual():
    """删除双轨钢琴卷帘中的音符"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = str(data.get('track_id', '1'))
        note_index = int(data.get('note_index', 0))

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        if track_id not in project_data['tracks']:
            return jsonify({'success': False, 'error': f'轨道 {track_id} 不存在'}), 400

        if int(track_id) not in [1, 2]:
            return jsonify({
                'success': False,
                'error': f'只允许编辑轨道1（主旋律）和轨道2（和弦），当前轨道: {track_id}'
            }), 400

        track = project_data['tracks'][track_id]
        if note_index < 0 or note_index >= len(track['notes']):
            return jsonify({'success': False, 'error': '音符索引超出范围'}), 400

        deleted_note = track['notes'].pop(note_index)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"deleted_note_track{track_id}_{timestamp}.wav")
        generate_full_audio(project_data, audio_filename)

        return jsonify({
            'success': True,
            'message': f"已从轨道{track_id}删除音符: {NOTE_MAP.get(deleted_note['pitch'], deleted_note['pitch'])}",
            'updated_project': project_data,
            'new_audio_url': f"/files/generated_audio/deleted_note_track{track_id}_{timestamp}.wav",
            'deleted_note': deleted_note
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/play-dual-tracks', methods=['POST'])
def play_dual_tracks():
    """播放双轨（轨道1和轨道2合并播放，或单独播放）"""
    try:
        data = request.json
        project_data = data.get('project', {})
        play_mode = data.get('mode', 'both')

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        if play_mode == 'track1':
            audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"solo_track1_{timestamp}.wav")
            generate_full_audio(project_data, audio_filename, solo_track_id=1)
            track_info = '轨道1（主旋律）'
        elif play_mode == 'track2':
            audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"solo_track2_{timestamp}.wav")
            generate_full_audio(project_data, audio_filename, solo_track_id=2)
            track_info = '轨道2（和弦）'
        else:
            audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"dual_tracks_{timestamp}.wav")
            generate_full_audio(project_data, audio_filename, selected_tracks=[1, 2])
            track_info = '轨道1+轨道2（合并）'

        return jsonify({
            'success': True,
            'audio_url': f"/files/generated_audio/{os.path.basename(audio_filename)}",
            'track_info': track_info,
            'mode': play_mode,
            'message': f'{track_info} 音频已生成'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/get-track-notes', methods=['POST'])
def get_track_notes():
    """获取指定轨道的音符"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = str(data.get('track_id', '1'))

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        if track_id not in project_data['tracks']:
            return jsonify({'success': False, 'error': f'轨道 {track_id} 不存在'}), 400

        track = project_data['tracks'][track_id]
        notes = track.get('notes', [])

        track_color = track.get('color', '#64b5f6')
        for note in notes:
            note['track_id'] = int(track_id)
            note['track_color'] = track_color
            note['track_name'] = track.get('cn_name', f'轨道{track_id}')

        return jsonify({
            'success': True,
            'track_id': track_id,
            'track_name': track.get('cn_name', f'轨道{track_id}'),
            'track_color': track_color,
            'notes': notes,
            'note_count': len(notes)
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/preview-note', methods=['POST'])
def preview_note():
    """生成单个音符的短促试听音频"""
    try:
        data = request.json
        pitch = int(data.get('pitch', 60))
        duration = float(data.get('duration', 0.3))
        volume = int(data.get('volume', 100))
        instrument = data.get('instrument', 'piano')

        duration = min(duration, 2.0)

        note = {
            'pitch': pitch,
            'time': 0,
            'duration': duration,
            'volume': volume
        }

        import soundfile as sf
        sr = 44100

        if instrument == 'drums':
            note_audio = generate_note_audio(note, 'drums', instrument)
        elif instrument == 'bass':
            note_audio = generate_note_audio(note, 'bass', instrument)
        elif instrument == 'strings':
            note_audio = generate_note_audio(note, 'strings', instrument)
        elif instrument == 'synth_lead':
            note_audio = generate_note_audio(note, 'synth_lead', instrument)
        elif instrument == 'pluck':
            note_audio = generate_note_audio(note, 'pluck', instrument)
        else:
            note_audio = generate_note_audio(note, 'piano', instrument)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        preview_filename = os.path.join(app.config['GENERATED_FOLDER'], f"preview_note_{timestamp}.wav")

        max_amp = np.max(np.abs(note_audio))
        if max_amp > 0:
            note_audio = note_audio / max_amp * 0.5

        sf.write(preview_filename, note_audio, sr)

        return jsonify({
            'success': True,
            'preview_url': f"/files/generated_audio/preview_note_{timestamp}.wav",
            'duration': duration,
            'message': f'试听音频生成成功，时长 {duration} 秒'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/play-modified', methods=['POST'])
def play_modified():
    """播放修改后的完整音乐"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = data.get('track_id')

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        if track_id:
            audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"track_{track_id}_{timestamp}.wav")
            generate_full_audio(project_data, audio_filename, solo_track_id=track_id)
            track_info = f'轨道 {track_id}'
        else:
            audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"modified_{timestamp}.wav")
            generate_full_audio(project_data, audio_filename)
            track_info = '全部轨道'

        return jsonify({
            'success': True,
            'audio_url': f"/files/generated_audio/{os.path.basename(audio_filename)}",
            'track_info': track_info,
            'message': f'{track_info} 音频已生成，准备播放'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/generate-track-audio', methods=['POST'])
def generate_track_audio_api():
    """生成指定轨道的音频"""
    try:
        data = request.json
        project_data = data.get('project', {})
        track_id = int(data.get('track_id', 1))

        if not project_data or 'tracks' not in project_data:
            return jsonify({'success': False, 'error': '无效的项目数据'}), 400

        if str(track_id) not in project_data['tracks']:
            return jsonify({'success': False, 'error': f'轨道 {track_id} 不存在'}), 400

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        audio_filename = os.path.join(app.config['GENERATED_FOLDER'], f"solo_track_{track_id}_{timestamp}.wav")

        generate_full_audio(project_data, audio_filename, solo_track_id=track_id)

        return jsonify({
            'success': True,
            'audio_url': f"/files/generated_audio/solo_track_{track_id}_{timestamp}.wav",
            'track_id': track_id,
            'track_name': project_data['tracks'][str(track_id)]['cn_name'],
            'message': f'轨道 {track_id} 音频已生成'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/musicgen-info', methods=['GET'])
def musicgen_info():
    """获取MusicGen模型信息"""
    return jsonify({
        'success': True,
        'model': {
            'name': musicgen_model.model_name,
            'loaded': musicgen_model.loaded,
            'sampling_rate': musicgen_model.sampling_rate,
            'supported_genres': musicgen_model.supported_genres,
            'supports_text_prompts': musicgen_model.supported_prompts,
            'description': "Meta MusicGen large model (virtual) - 文本到音乐生成模型",
            'capabilities': [
                "文本提示词生成音乐",
                "多风格音乐生成",
                "32kHz高保真音频",
                "支持10-300秒时长",
                "保留MIDI编辑能力"
            ]
        }
    })


# ==================== 文件管理接口 ====================
@app.route('/api/upload-audio', methods=['POST'])
def upload_audio():
    """上传音频文件"""
    try:
        if 'audio_files' in request.files:
            files = request.files.getlist('audio_files')
            uploaded_files = []

            for file in files:
                if file.filename == '' or not allowed_file(file.filename):
                    continue

                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                uploaded_files.append({
                    'name': filename,
                    'url': f"/files/uploads/{filename}"
                })

            return jsonify({
                'success': True,
                'count': len(uploaded_files),
                'files': uploaded_files,
                'message': f"成功上传 {len(uploaded_files)} 个文件"
            })

        elif 'audio_file' in request.files:
            file = request.files['audio_file']

            if file.filename == '':
                return jsonify({'success': False, 'error': '文件名为空'}), 400

            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                return jsonify({
                    'success': True,
                    'filename': filename,
                    'file_url': f"/files/uploads/{filename}"
                })

        return jsonify({'success': False, 'error': '不支持的文件格式或未选择文件'}), 400

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/save-project', methods=['POST'])
def save_project():
    """保存项目文件"""
    try:
        data = request.json
        project_data = data.get('project', {})
        project_name = data.get('name', f"project_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

        if not project_data:
            return jsonify({'success': False, 'error': '项目数据为空'}), 400

        project_name = secure_filename(project_name)
        if not project_name.endswith('.json'):
            project_name += '.json'

        filename = os.path.join(app.config['PROJECTS_FOLDER'], project_name)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(project_data, f, ensure_ascii=False, indent=2)

        return jsonify({
            'success': True,
            'message': f"项目 {project_name} 保存成功",
            'filename': project_name,
            'file_url': f"/files/projects/{project_name}"
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/load-project', methods=['POST'])
def load_project():
    """加载项目文件"""
    try:
        data = request.json
        filename = data.get('filename', '')

        if not filename:
            return jsonify({'success': False, 'error': '文件名为空'}), 400

        filepath = os.path.join(app.config['PROJECTS_FOLDER'], filename)

        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': '文件不存在'}), 404

        with open(filepath, 'r', encoding='utf-8') as f:
            project_data = json.load(f)

        return jsonify({
            'success': True,
            'project': project_data
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/get-effect-params', methods=['POST'])
def get_effect_params():
    """获取效果器参数"""
    data = request.json
    effect_name = data.get('effect', '')
    effect = EFFECTS.get(effect_name, {'params': ['wet', 'depth'], 'defaults': [0.5, 0.5]})
    return jsonify({'params': effect})


@app.route('/api/apply-effect', methods=['POST'])
def apply_effect():
    """应用音频效果器"""
    try:
        data = request.json
        track_id = data.get('track_id')
        effect_name = data.get('effect')
        params = data.get('params', {})
        audio_path = data.get('audio_file', '').replace('/files/', '')

        try:
            import soundfile as sf

            if audio_path.startswith('uploads/'):
                actual_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_path.replace('uploads/', ''))
            elif audio_path.startswith('generated_audio/'):
                actual_path = os.path.join(app.config['GENERATED_FOLDER'], audio_path.replace('generated_audio/', ''))
            else:
                actual_path = audio_path

            y, sr = sf.read(actual_path)
        except Exception as e:
            return jsonify({
                'success': True,
                'processed_audio': data.get('audio_file'),
                'message': f"效果器模拟应用成功（实际音频处理模块未加载：{str(e)}）"
            })

        if effect_name == 'Reverb':
            if len(y.shape) == 2:
                y[:, 0] = apply_reverb(y[:, 0], sr, params)
                y[:, 1] = apply_reverb(y[:, 1], sr, params)
            else:
                y = apply_reverb(y, sr, params)
        elif effect_name == 'Delay':
            if len(y.shape) == 2:
                y[:, 0] = apply_delay(y[:, 0], sr, params)
                y[:, 1] = apply_delay(y[:, 1], sr, params)
            else:
                y = apply_delay(y, sr, params)
        elif effect_name == 'EQ (3-band)':
            if len(y.shape) == 2:
                y[:, 0] = apply_eq_3band(y[:, 0], sr, params)
                y[:, 1] = apply_eq_3band(y[:, 1], sr, params)
            else:
                y = apply_eq_3band(y, sr, params)
        elif effect_name == 'Distortion':
            if len(y.shape) == 2:
                y[:, 0] = apply_distortion(y[:, 0], params)
                y[:, 1] = apply_distortion(y[:, 1], params)
            else:
                y = apply_distortion(y, params)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"processed_{timestamp}_{os.path.basename(audio_path)}"
        output_path = os.path.join(app.config['GENERATED_FOLDER'], output_filename)

        y = y / np.max(np.abs(y)) if np.max(np.abs(y)) > 0 else y
        sf.write(output_path, y, sr)

        return jsonify({
            'success': True,
            'processed_audio': f"/files/generated_audio/{output_filename}"
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/files/<path:filename>')
def serve_files(filename):
    """提供文件访问"""
    try:
        if filename.startswith('uploads/'):
            return send_from_directory(app.config['UPLOAD_FOLDER'], filename.replace('uploads/', ''))
        elif filename.startswith('generated_audio/'):
            return send_from_directory(app.config['GENERATED_FOLDER'], filename.replace('generated_audio/', ''))
        elif filename.startswith('projects/'):
            return send_from_directory(app.config['PROJECTS_FOLDER'], filename.replace('projects/', ''))
        else:
            return "Access denied", 403

    except FileNotFoundError:
        return "File not found", 404
    except Exception as e:
        return f"Error: {str(e)}", 500


@app.route('/favicon.ico')
def favicon():
    """favicon路由"""
    return '', 204


@app.route('/api/list-projects', methods=['GET'])
def list_projects():
    """列出所有保存的项目文件"""
    try:
        projects = []
        if os.path.exists(app.config['PROJECTS_FOLDER']):
            for filename in os.listdir(app.config['PROJECTS_FOLDER']):
                if filename.endswith('.json'):
                    projects.append(filename)

        return jsonify({
            'success': True,
            'projects': projects
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/list-files', methods=['GET'])
def list_files():
    """列出指定类型的文件"""
    try:
        file_type = request.args.get('type', 'uploaded')
        folder = app.config['UPLOAD_FOLDER'] if file_type == 'uploaded' else app.config['GENERATED_FOLDER']

        files = []
        if os.path.exists(folder):
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)
                if os.path.isfile(file_path):
                    stat = os.stat(file_path)
                    files.append({
                        'name': filename,
                        'url': f'/files/{file_type}/{filename}',
                        'size': format_file_size(stat.st_size),
                        'type': get_file_type(filename),
                        'date': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                    })

        return jsonify({
            'success': True,
            'files': files
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/delete-file', methods=['POST'])
def delete_file():
    """删除文件"""
    try:
        data = request.get_json()
        file_url = data.get('file_url', '')

        if '/uploads/' in file_url:
            filename = file_url.split('/uploads/')[-1]
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        elif '/generated_audio/' in file_url:
            filename = file_url.split('/generated_audio/')[-1]
            file_path = os.path.join(app.config['GENERATED_FOLDER'], filename)
        else:
            return jsonify({
                'success': False,
                'error': '无效的文件路径'
            }), 400

        if os.path.exists(file_path):
            os.remove(file_path)
            return jsonify({
                'success': True,
                'message': '文件已删除'
            })
        else:
            return jsonify({
                'success': False,
                'error': '文件不存在'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/delete-project', methods=['POST'])
def delete_project():
    """删除项目文件"""
    try:
        data = request.get_json()
        filename = data.get('filename', '')
        file_path = os.path.join(app.config['PROJECTS_FOLDER'], filename)

        if os.path.exists(file_path):
            os.remove(file_path)
            return jsonify({
                'success': True,
                'message': '项目已删除'
            })
        else:
            return jsonify({
                'success': False,
                'error': '项目文件不存在'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ==================== MIDI生成函数 ====================
def generate_midi_file(project_data, filename):
    """生成MIDI文件"""
    try:
        midi = MIDIFile(len(project_data['tracks']), adjust_origin=True)
        tempo = project_data['tempo']

        for track_id in project_data['tracks']:
            track_num = int(track_id) - 1
            track_name = project_data['tracks'][track_id]['name']
            midi.addTempo(track_num, 0, tempo)
            midi.addTrackName(track_num, 0, track_name.encode('ascii', 'ignore').decode('ascii'))

            instrument = project_data['tracks'][track_id]['instrument']
            channel = 9 if instrument == 'drums' else track_num % 16

            for note in project_data['tracks'][track_id]['notes']:
                midi.addNote(
                    track_num,
                    channel,
                    note['pitch'],
                    note['time'],
                    note['duration'],
                    note['volume']
                )

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'wb') as f:
            midi.writeFile(f)

    except Exception as e:
        print(f"MIDI生成错误: {e}")
        import traceback
        traceback.print_exc()


# ==================== 启动服务器 ====================
if __name__ == '__main__':
    print("🎵 AI音乐生成器启动")
    print(f"🔊 使用模型: {musicgen_model.model_name}")
    print("🎹 支持钢琴/贝斯/鼓组/弦乐/合成器/弹拨音色区分")
    print("🎼 支持钢琴卷帘窗音符编辑")
    print("📝 支持文本提示词生成音乐")
    print("🎲 新增10种音乐风格，每次生成随机调式、和弦、节奏组合")
    print("🔊 生成真实可播放的WAV音频文件")
    print("💾 项目文件自动保存到 projects 文件夹")
    print("🎵 音频文件自动保存到 generated_audio 文件夹")
    print("🌐 访问地址: http://localhost:5000")
    print("=" * 50)

    # 检查依赖
    try:
        import soundfile as sf

        print("✓ soundfile 已安装")
    except ImportError:
        print("✗ soundfile 未安装，请运行: pip install soundfile")
        print("  降级方案将使用简单波形生成")

    try:
        import numpy as np

        print("✓ numpy 已安装")
    except ImportError:
        print("✗ numpy 未安装，请运行: pip install numpy")

    # 显示目录信息
    print(f"\n📁 工作目录: {BASE_DIR}")
    print(f"📁 上传文件夹: {UPLOAD_FOLDER}")
    print(f"📁 生成音频文件夹: {GENERATED_FOLDER}")
    print(f"📁 项目文件夹: {PROJECTS_FOLDER}")

    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        use_reloader=False,
        threaded=True
    )