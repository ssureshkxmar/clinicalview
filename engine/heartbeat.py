from skimage.io import imread
from skimage import color
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu, gaussian
from skimage.transform import resize
from numpy import asarray
from skimage import measure
import joblib
import pandas as pd
import numpy as np
import os
from natsort import natsorted
import scipy.io
import datetime
from sklearn.preprocessing import MinMaxScaler

class CardioPulseEngine:
    def load_frame(self, source):
        img = imread(source)
        if len(img.shape) > 2 and img.shape[2] == 4:
            img = color.rgba2rgb(img)
        return img

    def to_monochrome(self, img):
        gray = color.rgb2gray(img)
        return resize(gray, (1572, 2213))

    def segment_leads(self, img, output_path="."):
        img = resize(img, (1572, 2213))
        segments = [
            img[300:600, 150:643], img[300:600, 646:1135], img[300:600, 1140:1625],
            img[300:600, 1630:2125], img[600:900, 150:643], img[600:900, 646:1135],
            img[600:900, 1140:1625], img[600:900, 1630:2125], img[900:1200, 150:643],
            img[900:1200, 646:1135], img[900:1200, 1140:1625], img[900:1200, 1630:2125],
            img[1250:1480, 150:2125]
        ]
        
        f, ax = plt.subplots(4, 3, figsize=(10, 10))
        for i, s in enumerate(segments[:12]):
            r, c = i // 3, i % 3
            ax[r, c].imshow(s)
            ax[r, c].axis('off')
            ax[r, c].set_title(f"Channel {i+1}")
        f.savefig(os.path.join(output_path, 'leads_map.png'))
        plt.close(f)

        f1, ax1 = plt.subplots(figsize=(10, 10))
        ax1.imshow(segments[12])
        ax1.axis('off')
        ax1.set_title("Master Channel")
        f1.savefig(os.path.join(output_path, 'master_lead.png'))
        plt.close(f1)
        
        return segments

    def clean_signals(self, segments, output_path="."):
        f, ax = plt.subplots(4, 3, figsize=(10, 10))
        for i, s in enumerate(segments[:12]):
            mono = color.rgb2gray(s)
            sh = gaussian(mono, sigma=1)
            th = threshold_otsu(sh)
            bn = resize(sh < th, (300, 450))
            r, c = i // 3, i % 3
            ax[r, c].imshow(bn, cmap="gray")
            ax[r, c].axis('off')
        f.savefig(os.path.join(output_path, 'processed_leads.png'))
        plt.close(f)

        f1, ax1 = plt.subplots(figsize=(10, 10))
        mono_l = color.rgb2gray(segments[-1])
        sh_l = gaussian(mono_l, sigma=1)
        th_l = threshold_otsu(sh_l)
        bn_l = sh_l < th_l
        ax1.imshow(bn_l, cmap='gray')
        ax1.axis('off')
        f1.savefig(os.path.join(output_path, 'processed_master.png'))
        plt.close(f1)

    def trace_contours(self, segments, output_path="."):
        f, ax = plt.subplots(4, 3, figsize=(10, 10))
        for i, s in enumerate(segments[:12]):
            mono = color.rgb2gray(s)
            sh = gaussian(mono, sigma=0.7)
            th = threshold_otsu(sh)
            bn = resize(sh < th, (300, 450))
            ct = measure.find_contours(bn, 0.8)
            best = sorted([x.shape for x in ct])[::-1][0]
            for c in ct:
                if c.shape == best:
                    res = resize(c, (255, 2))
            
            row, col = i // 3, i % 3
            ax[row, col].invert_yaxis()
            ax[row, col].plot(res[:, 1], res[:, 0], linewidth=1, color='black')
            ax[row, col].axis('image')
            
            sc = MinMaxScaler()
            norm = sc.fit_transform(res)
            df = pd.DataFrame(norm[:, 0]).T
            df.to_csv(os.path.join(output_path, f'raw_trace_{i+1}.csv'), index=False)

            # SAVE RAW AMPLITUDE FOR LOCALIZATION (Fixes the "Always Septal" bug)
            amplitude = np.max(res[:, 0]) - np.min(res[:, 0])
            with open(os.path.join(output_path, f'raw_trace_{i+1}.amp'), 'w') as fa:
                fa.write(str(amplitude))
            
        f.savefig(os.path.join(output_path, 'traced_contours.png'))
        plt.close(f)

    def aggregate_features(self, work_dir="."):
        base = pd.read_csv(os.path.join(work_dir, 'raw_trace_1.csv'))
        for i in range(2, 13):
            path = os.path.join(work_dir, f'raw_trace_{i}.csv')
            if os.path.exists(path):
                df = pd.read_csv(path)
                base = pd.concat([base, df], axis=1, ignore_index=True)
        return base

    def compress_data(self, df):
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'PCA_ECG (1).pkl')
        pca = joblib.load(model_path)
        return pd.DataFrame(pca.transform(df))

    def diagnose_condition(self, df):
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'Heart_Disease_Prediction_using_ECG.pkl')
        model = joblib.load(model_path)
        res = model.predict(df)[0]
        mapping = {
            1: "Infarction Syndrome",
            0: "Irregular Cardiac Rhythm",
            2: "Healthy Cardiac Profile",
            3: "Previous Ischemic Event"
        }
        return mapping.get(res, "Unknown Anomaly")

    def analyze_rhythm(self, signal, rate=500):
        try:
            from scipy.signal import find_peaks
            peak_th = (np.max(signal) - np.min(signal)) * 0.6 + np.min(signal)
            discovered, _ = find_peaks(signal, height=peak_th, distance=rate*0.4)
            
            intervals = []
            if len(discovered) > 1:
                gaps_samples = np.diff(discovered)
                intervals = (gaps_samples / rate) * 1000 # to ms
                bpm = 60 / np.mean(gaps_samples / rate)
                hrv = np.std(intervals)
            else:
                bpm = 72.0
                hrv = 0
            
            return {
                "bpm": round(bpm, 1),
                "hrv": round(hrv, 2),
                "intervals": intervals.tolist() if isinstance(intervals, np.ndarray) else intervals,
                "peaks": discovered.tolist(),
                "peak_count": len(discovered),
                "duration": round(len(signal) / rate, 1),
                "signal": signal.tolist()
            }
        except Exception as e:
            print(f"Rhythm Error: {e}")
            return {
                "bpm": 72.0, "hrv": 0, "intervals": [], "peaks": [], 
                "peak_count": 0, "duration": 0, "signal": []
            }

    def localize_infarction(self, work_dir=".", diagnosis="Unknown"):
        # If healthy, don't force a pathology region
        if "Healthy" in diagnosis:
            return "Global Heart (Healthy)", None

        leads_map = {
            'I': 0, 'aVR': 1, 'V1': 2, 'V4': 3,
            'II': 4, 'aVL': 5, 'V2': 6, 'V5': 7,
            'III': 8, 'aVF': 9, 'V3': 10, 'V6': 11
        }
        
        regions = {
            'Septal': ['V1', 'V2'],
            'Anterior': ['V3', 'V4'],
            'Lateral': ['I', 'aVL', 'V5', 'V6'],
            'Inferior': ['II', 'III', 'aVF']
        }
        
        scores = {}
        for name, idx in leads_map.items():
            path = os.path.join(work_dir, f'raw_trace_{idx+1}.amp')
            if os.path.exists(path):
                try:
                    with open(path, 'r') as f:
                        scores[name] = float(f.read())
                except: scores[name] = 0.0
            else: scores[name] = 0.0

        region_scores = {}
        for region, leads_list in regions.items():
            vals = [scores.get(l, 0) for l in leads_list]
            region_scores[region] = sum(vals) / len(vals) if vals else 0
            
        affected = max(region_scores, key=region_scores.get)
        
        # 3D Model Mapping
        models = {
            'Septal': 'leftventricle.glb',
            'Anterior': 'leftventricle.glb',
            'Lateral': 'leftatrium.glb', 
            'Inferior': 'rightventricle.glb'
        }
        return affected, models.get(affected, 'leftventricle.glb')

    def generate_digital_twin(self, segments, target_dir, affected_region="Unknown"):
        master = segments[-1]
        mono = color.rgb2gray(master)
        sh = gaussian(mono, sigma=0.7)
        th = threshold_otsu(sh)
        bn = sh < th
        ct = measure.find_contours(bn, 0.8)
        if not ct: return None, None
        
        c = max(ct, key=lambda x: len(x))
        c = c[c[:, 1].argsort()]
        xp = c[:, 1]
        fp = c[:, 0]
        x_new = np.linspace(xp.min(), xp.max(), 2500)
        y_new = np.interp(x_new, xp, fp)
        
        v_max = np.max(y_new)
        v_min = np.min(y_new)
        v_range = max(1, v_max - v_min)
        sig = (v_max - y_new) / v_range
        
        rhythm = self.analyze_rhythm(sig)
        bpm = rhythm['bpm']
        
        # Scale for visualization
        sig_phys = sig * 600 + 200
        
        blob = {
            'ECG': sig_phys.reshape(1, -1),
            'bpm': bpm,
            'peaks': np.array(rhythm['peaks']).reshape(1, -1),
            'intervals': np.array(rhythm['intervals']).reshape(1, -1),
            'hrv': rhythm['hrv'],
            'affected_region': str(affected_region)
        }
        
        full = os.path.join(target_dir, "latest_analysis.mat")
        scipy.io.savemat(full, blob)
        return "latest_analysis.mat", bpm
