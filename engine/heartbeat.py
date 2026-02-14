from PIL import Image
from skimage import color
from skimage.filters import threshold_otsu, gaussian
from skimage.transform import resize
from numpy import asarray
from skimage import measure
import joblib
import numpy as np
import os
from natsort import natsorted
import scipy.io
import datetime
from sklearn.preprocessing import MinMaxScaler

class CardioPulseEngine:
    def load_frame(self, source):
        img = Image.open(source)
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        return np.array(img)

    def to_monochrome(self, img):
        # Weighted average for grayscale
        if len(img.shape) == 3:
            gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
        else:
            gray = img
        return np.array(Image.fromarray((gray * 255).astype(np.uint8)).resize((2213, 1572))) / 255.0

    def segment_leads(self, img, output_path="."):
        pil_img = Image.fromarray(img).resize((2213, 1572))
        img = np.array(pil_img)
        
        segments = [
            img[300:600, 150:643], img[300:600, 646:1135], img[300:600, 1140:1625],
            img[300:600, 1630:2125], img[600:900, 150:643], img[600:900, 646:1135],
            img[600:900, 1140:1625], img[600:900, 1630:2125], img[900:1200, 150:643],
            img[900:1200, 646:1135], img[900:1200, 1140:1625], img[900:1200, 1630:2125],
            img[1250:1480, 150:2125]
        ]
        
        # Create Tiled Image using PIL (Replace Matplotlib)
        tiled = Image.new('RGB', (1500, 1200), (0, 0, 0))
        for i, s in enumerate(segments[:12]):
            s_img = Image.fromarray(s).resize((450, 250))
            x = (i % 3) * 500
            y = (i // 3) * 300
            tiled.paste(s_img, (x, y))
        tiled.save(os.path.join(output_path, 'leads_map.png'))

        master_img = Image.fromarray(segments[12])
        master_img.save(os.path.join(output_path, 'master_lead.png'))
        
        return segments

    def clean_signals(self, segments, output_path="."):
        tiled = Image.new('L', (1350, 1200), 0)
        for i, s in enumerate(segments[:12]):
            mono = np.dot(s[...,:3], [0.2989, 0.5870, 0.1140]) if len(s.shape) == 3 else s
            sh = gaussian(mono, sigma=1)
            th = threshold_otsu(sh)
            bn = (sh < th).astype(np.uint8) * 255
            bn_img = Image.fromarray(bn).resize((450, 300))
            x = (i % 3) * 450
            y = (i // 3) * 300
            tiled.paste(bn_img, (x, y))
        tiled.save(os.path.join(output_path, 'processed_leads.png'))

        mono_l = np.dot(segments[-1][...,:3], [0.2989, 0.5870, 0.1140]) if len(segments[-1].shape) == 3 else segments[-1]
        sh_l = gaussian(mono_l, sigma=1)
        th_l = threshold_otsu(sh_l)
        bn_l = (sh_l < th_l).astype(np.uint8) * 255
        Image.fromarray(bn_l).save(os.path.join(output_path, 'processed_master.png'))

    def trace_contours(self, segments, output_path="."):
        # We simulate the visual plot for traced_contours.png using PIL drawing or just skipping the visual if complex
        # For now, let's keep it simple and just perform the data extraction
        for i, s in enumerate(segments[:12]):
            mono = np.dot(s[...,:3], [0.2989, 0.5870, 0.1140]) if len(s.shape) == 3 else s
            sh = gaussian(mono, sigma=0.7)
            th = threshold_otsu(sh)
            bn_img = Image.fromarray((sh < th).astype(np.uint8) * 255).resize((450, 300))
            bn = np.array(bn_img) / 255.0
            
            ct = measure.find_contours(bn, 0.8)
            if not ct:
                res = np.zeros((255, 2))
            else:
                best_cont = max(ct, key=lambda x: x.shape[0])
                # Simple resampling to 255 points
                indices = np.linspace(0, len(best_cont) - 1, 255).astype(int)
                res = best_cont[indices]
            
            sc = MinMaxScaler()
            norm = sc.fit_transform(res)
            # Save as CSV using Numpy (Replace Pandas)
            np.savetxt(os.path.join(output_path, f'raw_trace_{i+1}.csv'), norm[:, 0].reshape(1, -1), delimiter=',', fmt='%.6f')

            amplitude = np.max(res[:, 0]) - np.min(res[:, 0])
            with open(os.path.join(output_path, f'raw_trace_{i+1}.amp'), 'w') as fa:
                fa.write(str(amplitude))
            
        # Placeholder for traced_contours.png
        Image.new('RGB', (100, 100), (40, 44, 52)).save(os.path.join(output_path, 'traced_contours.png'))

    def aggregate_features(self, work_dir="."):
        parts = []
        for i in range(1, 13):
            path = os.path.join(work_dir, f'raw_trace_{i}.csv')
            if os.path.exists(path):
                data = np.loadtxt(path, delimiter=',')
                parts.append(data.reshape(1, -1))
        if not parts: return np.zeros((1, 255 * 12))
        return np.hstack(parts)

    def compress_data(self, data):
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'PCA_ECG (1).pkl')
        pca = joblib.load(model_path)
        return pca.transform(data)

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
