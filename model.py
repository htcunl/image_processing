"""
Model: Video işleme mantığı
OpenCV ile video işleme işlemlerini yönetir
"""
import cv2
import numpy as np
from PyQt6.QtCore import QObject


class VideoModel(QObject):
    """Video ve resim işleme modeli - OpenCV işlemlerini yönetir"""
    
    def __init__(self):
        super().__init__()
        self.cap = None
        self.current_frame = None
        self.original_image = None  # Resim modu için
        self.is_image_mode = False  # Resim modunda mı?
        self.video_path = None  # Video yolu (kesme için)
        self.current_time_seconds = 0  # Mevcut zaman (saniye cinsinden)
        
        # Efekt parametreleri
        self.blur_value = 0
        self.brightness_value = 0
        self.contrast_value = 1.0  # 0.0 - 3.0
        self.saturation_value = 0  # -100 - 100
        self.rotation_angle = 0  # 0, 90, 180, 270
        self.flip_horizontal = False
        self.flip_vertical = False
        self.flip_flop_enabled = False  # Flip-flop: her frame'de alternating flip
        self.flip_flop_frame_counter = 0
        self.grayscale_enabled = False
        self.sepia_enabled = False
        self.sharpen_enabled = False
        self.edge_detection_enabled = False
        
        # Yeni özellikler
        self.face_detection_enabled = False
        self.face_cascade = None
        self.timestamp_enabled = False
        self.roi_selected = False
        self.roi_coords = None  # (x, y, w, h)
        self.color_filter_enabled = False
        self.color_filter_type = 0  # 0: None, 1: Red, 2: Green, 3: Blue
        self.drawing_enabled = False
        self.drawing_points = []  # Çizim noktaları
        
        # Video yamalama
        self.video_patch_enabled = False
        self.patch_source_path = None
        self.patch_roi = None  # (x, y, w, h) - kaynak videodan ROI
        self.patch_target_position = None  # (x, y) - hedef konum
        self.patch_scale = 1.0  # Yama ölçeği (büyütme/küçültme)
        
        # Görüntü filtreleme (denoise)
        self.denoise_enabled = False
        self.denoise_h = 3.0  # Filter strength (0.0 - 30.0)
        self.denoise_h_color = 3.0  # Color filter strength (0.0 - 30.0)
        self.denoise_template_window = 7  # Template patch size (tek sayı, 3-21)
        self.denoise_search_window = 21  # Search window size (tek sayı, 5-31)
        
        # Özel metin ekleme (istediğimiz konuma)
        self.custom_text_enabled = False
        self.custom_text = ""
        self.custom_text_position = None  # (x, y) koordinatları
        self.custom_text_font_scale = 1.0  # Font boyutu (0.1 - 5.0)
        self.custom_text_color = (255, 255, 0)  # BGR renk (mavi, yeşil, kırmızı)
        self.custom_text_font = cv2.FONT_HERSHEY_SIMPLEX  # Font tipi
        self.custom_text_thickness = 2  # Çizgi kalınlığı (1-10)
        
        # Frame sayacı
        self.frame_counter = 0
        
        # HSL histogram analizi
        self.histogram_analysis_enabled = False
        self.reference_histogram = None
        
        # Codec seçimi
        self.video_codec = 'XVID'  # XVID, AVI1, H264
        
        # Video geriye sarma
        self.reverse_enabled = False
        
        # Saniye sayacı
        self.second_counter_enabled = False
        self.second_counter = 0
        
    def open_video(self, video_path):
        """Video dosyasını açar"""
        try:
            # Önce mevcut capture'ı kapat
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
            
            if not video_path or video_path == "":
                return False
            
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                return False
            
            # Video özelliklerini kontrol et
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                self.cap.release()
                self.cap = None
                return False
            
            # Video başına geri dön
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            self.is_image_mode = False
            self.video_path = video_path
            return True
        except Exception as e:
            print(f"Video açma hatası: {e}")
            import traceback
            traceback.print_exc()
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
            return False
    
    def load_face_cascade(self):
        """Haar Cascade yüz tespiti dosyasını yükler"""
        try:
            # OpenCV'nin varsayılan yüz tespiti dosyası
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                return False
            return True
        except:
            return False
    
    def open_camera(self, camera_index=0):
        """Kamerayı açar"""
        try:
            # Önce mevcut capture'ı kapat
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
            
            # Kamera açmayı dene - Windows için DirectShow backend
            try:
                self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            except:
                # Eğer CAP_DSHOW desteklenmiyorsa, varsayılan backend'i kullan
                self.cap = cv2.VideoCapture(camera_index)
            
            if not self.cap.isOpened():
                return False
            
            # Kamera buffer ayarları (daha iyi performans için)
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                # Kamera çözünürlüğünü ayarla (opsiyonel, daha hızlı başlatma için)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            except:
                pass  # Bazı kamerlarda bu ayarlar desteklenmeyebilir
            
            # Test için bir frame oku (kameranın gerçekten çalıştığını doğrula)
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                self.cap.release()
                self.cap = None
                return False
            
            self.is_image_mode = False
            self.video_path = None  # Kamera için video_path yok
            return True
        except Exception as e:
            print(f"Kamera açma hatası: {e}")
            import traceback
            traceback.print_exc()
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
            return False
    
    def open_image(self, image_path):
        """Resim dosyasını açar"""
        try:
            if not image_path or image_path == "":
                return False
            
            img = cv2.imread(image_path)
            if img is None:
                print(f"Resim okunamadı: {image_path}")
                return False
            
            if img.size == 0:
                print(f"Resim boş: {image_path}")
                return False
            
            self.original_image = img
            self.is_image_mode = True
            if self.cap is not None:
                try:
                    self.cap.release()
                except:
                    pass
                self.cap = None
            return True
        except Exception as e:
            print(f"Resim açma hatası: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_image_frame(self):
        """Resim modunda işlenmiş frame'i döndürür"""
        if not self.is_image_mode or self.original_image is None:
            return None
        
        processed = self.process_frame(self.original_image.copy())
        self.current_frame = processed
        return processed
    
    def read_frame(self):
        """Bir frame okur ve işler"""
        if self.cap is None:
            return None
        
        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return None
            
            # Mevcut zamanı hesapla (kamera için FPS genellikle 0 veya 30 olabilir)
            try:
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                frame_number = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
                if fps > 0:
                    self.current_time_seconds = frame_number / fps
            except:
                pass  # Kamera için FPS bilgisi alınamayabilir
            
            # Frame sayacını artır
            self.frame_counter += 1
            
            # Saniye sayacını güncelle (i % fps == 0 kontrolü)
            try:
                if self.second_counter_enabled and fps > 0 and int(fps) > 0:
                    if self.frame_counter % int(fps) == 0:
                        self.second_counter += 1
            except:
                pass
            
            # İşleme uygula
            processed_frame = self.process_frame(frame)
            self.current_frame = processed_frame
            return processed_frame
        except Exception as e:
            print(f"Frame okuma hatası: {e}")
            return None
    
    def process_frame(self, frame):
        """Frame'e tüm efektleri uygular"""
        processed = frame.copy()
        
        # Gri tonlama (en başta uygulanmalı)
        if self.grayscale_enabled:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        
        # Kenar tespiti (gri tonlamadan sonra)
        if self.edge_detection_enabled:
            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            processed = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        # Sepia efekti
        if self.sepia_enabled and not self.grayscale_enabled and not self.edge_detection_enabled:
            sepia_kernel = np.array([[0.272, 0.534, 0.131],
                                   [0.349, 0.686, 0.168],
                                   [0.393, 0.769, 0.189]])
            processed = cv2.transform(processed, sepia_kernel)
            processed = np.clip(processed, 0, 255).astype(np.uint8)
        
        # Keskinleştirme
        if self.sharpen_enabled and not self.edge_detection_enabled:
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            processed = cv2.filter2D(processed, -1, kernel)
            processed = np.clip(processed, 0, 255)
        
        # Bulanıklık uygula
        if self.blur_value > 0 and not self.sharpen_enabled and not self.edge_detection_enabled:
            kernel_size = self.blur_value * 2 + 1
            processed = cv2.GaussianBlur(processed, (kernel_size, kernel_size), 0)
        
        # Kontrast ve Parlaklık
        if self.contrast_value != 1.0 or self.brightness_value != 0:
            if not self.grayscale_enabled and not self.edge_detection_enabled:
                processed = cv2.convertScaleAbs(processed, alpha=self.contrast_value, beta=self.brightness_value)
            else:
                processed = cv2.convertScaleAbs(processed, alpha=self.contrast_value, beta=self.brightness_value)
        
        # Doygunluk
        if self.saturation_value != 0 and not self.grayscale_enabled and not self.edge_detection_enabled:
            hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1 + self.saturation_value / 100.0), 0, 255)
            processed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # Rotasyon
        if self.rotation_angle != 0:
            h, w = processed.shape[:2]
            center = (w // 2, h // 2)
            if self.rotation_angle == 90:
                matrix = cv2.getRotationMatrix2D(center, 90, 1.0)
                processed = cv2.warpAffine(processed, matrix, (h, w))
            elif self.rotation_angle == 180:
                matrix = cv2.getRotationMatrix2D(center, 180, 1.0)
                processed = cv2.warpAffine(processed, matrix, (w, h))
            elif self.rotation_angle == 270:
                matrix = cv2.getRotationMatrix2D(center, 270, 1.0)
                processed = cv2.warpAffine(processed, matrix, (h, w))
        
        # Flip-flop (alternating flip - her frame'de ters çevir)
        if self.flip_flop_enabled:
            self.flip_flop_frame_counter += 1
            if self.flip_flop_frame_counter % 2 == 1:
                processed = cv2.flip(processed, 1)  # Yatay flip
        # Normal flip (çevirme)
        elif self.flip_horizontal and self.flip_vertical:
            processed = cv2.flip(processed, -1)  # Her iki yönde
        elif self.flip_horizontal:
            processed = cv2.flip(processed, 1)  # Yatay
        elif self.flip_vertical:
            processed = cv2.flip(processed, 0)  # Dikey
        
        # Yüz tespiti ve blur sansürleme
        if self.face_detection_enabled:
            processed = self.detect_and_blur_faces(processed)
        
        # Renk filtresi
        if self.color_filter_enabled and self.color_filter_type > 0:
            processed = self.apply_color_filter(processed, self.color_filter_type)
        
        # ROI kırpma
        if self.roi_selected and self.roi_coords is not None:
            x, y, w, h = self.roi_coords
            if x >= 0 and y >= 0 and x+w <= processed.shape[1] and y+h <= processed.shape[0]:
                processed = processed[y:y+h, x:x+w]
        
        # Zaman damgası
        if self.timestamp_enabled:
            processed = self.add_timestamp(processed)
        
        # Çizim
        if self.drawing_enabled and len(self.drawing_points) > 0:
            processed = self.draw_points(processed)
        
        # Görüntü filtreleme (denoise)
        if self.denoise_enabled:
            processed = cv2.fastNlMeansDenoisingColored(
                processed, None,
                self.denoise_h, self.denoise_h_color,
                self.denoise_template_window, self.denoise_search_window
            )
        
        # Video yamalama
        if self.video_patch_enabled and self.patch_roi is not None:
            processed = self.apply_video_patch(processed)
        
        # Özel metin ekleme (istediğimiz konuma)
        if self.custom_text_enabled and self.custom_text and self.custom_text_position is not None:
            processed = self.add_custom_text(processed)
        
        # HSL histogram analizi
        if self.histogram_analysis_enabled:
            processed = self.analyze_histogram(processed)
        
        # Saniye sayacı
        if self.second_counter_enabled:
            processed = self.add_second_counter(processed)
        
        return processed
    
    def set_blur(self, value):
        """Bulanıklık değerini ayarla (0-20 arası)"""
        self.blur_value = max(0, min(20, value))
    
    def set_brightness(self, value):
        """Parlaklık değerini ayarla (-100 ile 100 arası)"""
        self.brightness_value = max(-100, min(100, value))
    
    def set_contrast(self, value):
        """Kontrast değerini ayarla (0-200 arası, 100 = normal = 1.0)"""
        self.contrast_value = max(0.1, min(3.0, value / 100.0))
    
    def set_saturation(self, value):
        """Doygunluk değerini ayarla (-100 ile 100 arası)"""
        self.saturation_value = max(-100, min(100, value))
    
    def set_rotation(self, angle):
        """Rotasyon açısını ayarla (0, 90, 180, 270)"""
        self.rotation_angle = angle
    
    def set_flip_horizontal(self, enabled):
        """Yatay çevirmeyi ayarla"""
        self.flip_horizontal = enabled
    
    def set_flip_vertical(self, enabled):
        """Dikey çevirmeyi ayarla"""
        self.flip_vertical = enabled
    
    def set_grayscale(self, enabled):
        """Gri tonlamayı ayarla"""
        self.grayscale_enabled = enabled
    
    def set_sepia(self, enabled):
        """Sepia efektini ayarla"""
        self.sepia_enabled = enabled
    
    def set_sharpen(self, enabled):
        """Keskinleştirmeyi ayarla"""
        self.sharpen_enabled = enabled
    
    def set_edge_detection(self, enabled):
        """Kenar tespitini ayarla"""
        self.edge_detection_enabled = enabled
    
    def reset_effects(self):
        """Tüm efektleri sıfırla"""
        self.blur_value = 0
        self.brightness_value = 0
        self.contrast_value = 1.0
        self.saturation_value = 0
        self.rotation_angle = 0
        self.flip_horizontal = False
        self.flip_vertical = False
        self.grayscale_enabled = False
        self.sepia_enabled = False
        self.sharpen_enabled = False
        self.edge_detection_enabled = False
        self.face_detection_enabled = False
        self.timestamp_enabled = False
        self.roi_selected = False
        self.roi_coords = None
        self.color_filter_enabled = False
        self.color_filter_type = 0
        self.drawing_enabled = False
        self.drawing_points = []
        self.video_patch_enabled = False
        self.patch_source_path = None
        self.patch_roi = None
        self.patch_target_position = None
        self.patch_scale = 1.0
        self.denoise_enabled = False
        self.denoise_h = 3.0
        self.denoise_h_color = 3.0
        self.denoise_template_window = 7
        self.denoise_search_window = 21
        self.flip_flop_enabled = False
        self.flip_flop_frame_counter = 0
        self.custom_text_enabled = False
        self.custom_text = ""
        self.custom_text_position = None
        self.custom_text_font_scale = 1.0
        self.custom_text_color = (255, 255, 0)  # Sarı
        self.custom_text_font = cv2.FONT_HERSHEY_SIMPLEX
        self.custom_text_thickness = 2
        self.frame_counter = 0
        self.histogram_analysis_enabled = False
        self.reference_histogram = None
        self.second_counter_enabled = False
        self.second_counter = 0
    
    def capture_frame(self):
        """Mevcut frame'i döndürür (kaydetmek için)"""
        return self.current_frame.copy() if self.current_frame is not None else None
    
    def get_video_properties(self):
        """Video özelliklerini döndürür (FPS, genişlik, yükseklik)"""
        if self.cap is None:
            return None, None, None
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return fps, width, height
    
    def reset_video_position(self):
        """Video pozisyonunu başa alır"""
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def detect_and_blur_faces(self, frame):
        """Yüzleri tespit eder ve blur uygular"""
        if self.face_cascade is None:
            if not self.load_face_cascade():
                return frame
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Yüz bölgesini blur ile sansürle
            face_roi = frame[y:y+h, x:x+w]
            blurred_face = cv2.blur(face_roi, (50, 50))
            frame[y:y+h, x:x+w] = blurred_face
        
        return frame
    
    def add_timestamp(self, frame):
        """Frame'e zaman damgası ekler"""
        # Zamanı MM:SS formatına çevir
        minutes = int(self.current_time_seconds // 60)
        seconds = int(self.current_time_seconds % 60)
        time_str = f"{minutes:02d}:{seconds:02d}"
        
        # Metni sol üst köşeye ekle
        cv2.putText(frame, time_str, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame
    
    def apply_color_filter(self, frame, filter_type):
        """Renk filtresi uygular (1: Red, 2: Green, 3: Blue)"""
        filtered = frame.copy()
        if filter_type == 1:  # Red
            filtered[:, :, 0] = 0  # Blue kanalını sıfırla
            filtered[:, :, 1] = 0  # Green kanalını sıfırla
        elif filter_type == 2:  # Green
            filtered[:, :, 0] = 0  # Blue kanalını sıfırla
            filtered[:, :, 2] = 0  # Red kanalını sıfırla
        elif filter_type == 3:  # Blue
            filtered[:, :, 1] = 0  # Green kanalını sıfırla
            filtered[:, :, 2] = 0  # Red kanalını sıfırla
        return filtered
    
    def draw_points(self, frame):
        """Çizim noktalarını frame'e çizer"""
        if len(self.drawing_points) == 0:
            return frame
        
        # Tek nokta varsa nokta çiz
        if len(self.drawing_points) == 1:
            x, y = self.drawing_points[0]
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            return frame
        
        # Birden fazla nokta varsa çizgilerle birleştir
        points = np.array(self.drawing_points, np.int32)
        # Çizgileri çiz
        for i in range(len(points) - 1):
            cv2.line(frame, tuple(points[i]), tuple(points[i + 1]), (0, 255, 0), 2)
        # Noktaları da çiz
        for point in points:
            cv2.circle(frame, tuple(point), 3, (0, 255, 0), -1)
        
        return frame
    
    def set_face_detection(self, enabled):
        """Yüz tespiti ve sansürlemeyi ayarla"""
        self.face_detection_enabled = enabled
        if enabled:
            self.load_face_cascade()
    
    def set_timestamp(self, enabled):
        """Zaman damgası eklemeyi ayarla"""
        self.timestamp_enabled = enabled
    
    def set_roi(self, x, y, w, h):
        """ROI bölgesini ayarla"""
        self.roi_coords = (x, y, w, h)
        self.roi_selected = True
    
    def clear_roi(self):
        """ROI seçimini temizle"""
        self.roi_selected = False
        self.roi_coords = None
    
    def set_color_filter(self, enabled, filter_type=0):
        """Renk filtresini ayarla"""
        self.color_filter_enabled = enabled
        self.color_filter_type = filter_type
    
    def set_drawing(self, enabled):
        """Çizim modunu ayarla"""
        self.drawing_enabled = enabled
        if not enabled:
            self.drawing_points = []
    
    def add_drawing_point(self, x, y):
        """Çizim noktası ekle"""
        if self.drawing_enabled:
            self.drawing_points.append([x, y])
    
    def clear_drawing(self):
        """Çizimi temizle"""
        self.drawing_points = []
    
    def set_video_patch(self, enabled, source_path=None, patch_roi=None, target_position=None, scale=1.0):
        """Video yamalama ayarla"""
        self.video_patch_enabled = enabled
        self.patch_source_path = source_path
        self.patch_roi = patch_roi
        self.patch_target_position = target_position
        self.patch_scale = max(0.1, min(5.0, scale))  # 0.1 ile 5.0 arası
    
    def apply_video_patch(self, frame):
        """Video yamalama uygula"""
        if self.patch_source_path is None or self.patch_roi is None:
            return frame
        
        try:
            # Kaynak video/resim'den frame oku
            patch_frame = None
            
            # Resim mi video mu kontrol et
            if self.patch_source_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                patch_frame = cv2.imread(self.patch_source_path)
            else:
                patch_cap = cv2.VideoCapture(self.patch_source_path)
                if not patch_cap.isOpened():
                    return frame
                patch_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, patch_frame = patch_cap.read()
                patch_cap.release()
                if not ret:
                    return frame
            
            if patch_frame is None:
                return frame
            
            # Patch ROI'den bölgeyi al
            px, py, pw, ph = self.patch_roi
            
            # Sınır kontrolleri
            if px < 0 or py < 0 or pw <= 0 or ph <= 0:
                return frame
            if px + pw > patch_frame.shape[1] or py + ph > patch_frame.shape[0]:
                return frame
            
            patch_region = patch_frame[py:py+ph, px:px+pw]
            
            # Ölçekleme uygula
            if self.patch_scale != 1.0:
                new_w = int(pw * self.patch_scale)
                new_h = int(ph * self.patch_scale)
                if new_w > 0 and new_h > 0:
                    patch_region = cv2.resize(patch_region, (new_w, new_h))
                    pw, ph = new_w, new_h
            
            # Hedef konuma yapıştır
            if patch_region.size > 0:
                h, w = frame.shape[:2]
                
                # Hedef konum belirlenmişse onu kullan, yoksa (0,0)
                target_x = self.patch_target_position[0] if self.patch_target_position else 0
                target_y = self.patch_target_position[1] if self.patch_target_position else 0
                
                # Sınır kontrolleri ve kırpma
                end_x = min(target_x + pw, w)
                end_y = min(target_y + ph, h)
                src_w = end_x - target_x
                src_h = end_y - target_y
                
                if src_w > 0 and src_h > 0 and target_x >= 0 and target_y >= 0:
                    # Kırpılmış patch bölgesi
                    patch_cropped = patch_region[0:src_h, 0:src_w]
                    frame[target_y:end_y, target_x:end_x] = patch_cropped
        except Exception as e:
            import traceback
            print(f"Video yamalama hatası: {e}")
            traceback.print_exc()
        
        return frame
    
    def set_denoise(self, enabled, h=None, h_color=None, template_window=None, search_window=None):
        """Görüntü filtrelemeyi (denoise) ayarla"""
        self.denoise_enabled = enabled
        if h is not None:
            self.denoise_h = max(0.0, min(30.0, float(h)))
        if h_color is not None:
            self.denoise_h_color = max(0.0, min(30.0, float(h_color)))
        if template_window is not None:
            # Tek sayı olmalı, 3-21 arası
            val = int(template_window)
            if val % 2 == 0:
                val += 1
            self.denoise_template_window = max(3, min(21, val))
        if search_window is not None:
            # Tek sayı olmalı, 5-31 arası
            val = int(search_window)
            if val % 2 == 0:
                val += 1
            self.denoise_search_window = max(5, min(31, val))
    
    def set_flip_flop(self, enabled):
        """Flip-flop efektini ayarla (her frame'de alternating flip)"""
        self.flip_flop_enabled = enabled
        self.flip_flop_frame_counter = 0
    
    def add_custom_text(self, frame):
        """Özel metni belirtilen konuma ekler"""
        if not self.custom_text or self.custom_text_position is None:
            return frame
        
        try:
            x, y = self.custom_text_position
            h, w = frame.shape[:2]
            
            # Koordinatlar frame sınırları içinde mi kontrol et
            if x < 0 or y < 0 or x >= w or y >= h:
                return frame
            
            # Metni ekle
            cv2.putText(frame, self.custom_text, (x, y), 
                       self.custom_text_font, self.custom_text_font_scale, 
                       self.custom_text_color, self.custom_text_thickness)
        except Exception as e:
            print(f"Özel metin ekleme hatası: {e}")
        
        return frame
    
    def set_custom_text(self, enabled, text="", position=None, font_scale=None, color=None, font=None, thickness=None):
        """Özel metin ayarla"""
        self.custom_text_enabled = enabled
        self.custom_text = text if text else ""
        self.custom_text_position = position  # (x, y) tuple veya None
        if font_scale is not None:
            self.custom_text_font_scale = max(0.1, min(5.0, font_scale))
        if color is not None:
            self.custom_text_color = color  # BGR tuple
        if font is not None:
            self.custom_text_font = font
        if thickness is not None:
            self.custom_text_thickness = max(1, min(10, int(thickness)))
    
    def set_custom_text_properties(self, font_scale=None, color=None, font=None, thickness=None):
        """Özel metin özelliklerini ayarla"""
        if font_scale is not None:
            self.custom_text_font_scale = max(0.1, min(5.0, font_scale))
        if color is not None:
            self.custom_text_color = color  # BGR tuple
        if font is not None:
            self.custom_text_font = font
        if thickness is not None:
            self.custom_text_thickness = max(1, min(10, int(thickness)))
    
    def analyze_histogram(self, frame):
        """HSL histogram analizi ve absdiff"""
        try:
            # HSL dönüşümü
            hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
            lightness = hls[:, :, 1]  # Lightness kanalı
            
            # Histogram hesapla
            hist = cv2.calcHist([lightness], [0], None, [256], [0, 256])
            
            # Histogram eğrisini çiz (her frame'de)
            frame = self.draw_histogram(frame, hist)
            
            # İlk frame ise referans histogram'ı kaydet
            if self.reference_histogram is None:
                self.reference_histogram = hist.copy()
                # İlk frame'de referans kaydedildi mesajı
                h, w = frame.shape[:2]
                cv2.putText(frame, "Reference Histogram Saved", (10, h - 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                return frame
            
            # Histogram farkını hesapla (numpy abs ile)
            hist_flat = hist.flatten().astype(np.float32)
            ref_flat = self.reference_histogram.flatten().astype(np.float32)
            hist_diff = np.abs(hist_flat - ref_flat)
            diff_value = np.sum(hist_diff)
            
            # Fark değerini görüntüye yaz
            h, w = frame.shape[:2]
            text = f"Hist Diff: {int(diff_value)}"
            cv2.putText(frame, text, (10, h - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        except Exception as e:
            import traceback
            print(f"Histogram analizi hatası: {e}")
            traceback.print_exc()
        
        return frame
    
    def draw_histogram(self, frame, hist):
        """Histogram eğrisini frame üzerine çizer"""
        try:
            h, w = frame.shape[:2]
            
            # Histogram görselleştirme boyutları
            hist_w = 300
            hist_h = 200
            hist_img = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
            
            # Histogram'ı normalize et
            hist_flat = hist.flatten().astype(np.float32)
            hist_normalized = np.zeros_like(hist_flat, dtype=np.float32)
            cv2.normalize(hist_flat, hist_normalized, 0, hist_h, cv2.NORM_MINMAX)
            hist_normalized = hist_normalized.astype(np.int32)
            
            # Histogram eğrisini çiz
            for i in range(255):
                y1 = max(0, min(hist_h - 1, hist_h - int(hist_normalized[i])))
                y2 = max(0, min(hist_h - 1, hist_h - int(hist_normalized[i + 1])))
                pt1 = (int(i * hist_w / 256), y1)
                pt2 = (int((i + 1) * hist_w / 256), y2)
                cv2.line(hist_img, pt1, pt2, (255, 255, 0), 1)
            
            # Histogram görüntüsünü frame'in sağ üst köşesine yerleştir
            y_offset = 10
            x_offset = w - hist_w - 10
            
            # Sınır kontrolü
            if x_offset >= 0 and y_offset >= 0 and x_offset + hist_w <= w and y_offset + hist_h <= h:
                frame[y_offset:y_offset + hist_h, x_offset:x_offset + hist_w] = hist_img
                
                # Başlık ekle
                cv2.putText(frame, "Histogram", (x_offset, y_offset - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        except:
            pass  # Hata durumunda frame'i olduğu gibi döndür
        
        return frame
    
    def set_histogram_analysis(self, enabled):
        """HSL histogram analizini ayarla"""
        self.histogram_analysis_enabled = enabled
        if enabled:
            self.reference_histogram = None  # Referans histogram'ı sıfırla
        else:
            self.reference_histogram = None
    
    def set_video_codec(self, codec):
        """Video codec'ini ayarla ('XVID', 'AVI1', 'H264')"""
        self.video_codec = codec
    
    def get_codec_fourcc(self):
        """Seçili codec için fourcc döndürür"""
        codec_map = {
            'XVID': 'XVID',  # Dengeli sıkıştırma, yaygın kullanım
            'AVI1': 'I420',  # Genellikle daha büyük dosya boyutu (alternatif: 'MJPG')
            'H264': 'avc1'   # Yüksek verimlilik, modern standart (alternatif: 'H264')
        }
        return codec_map.get(self.video_codec, 'XVID')
    
    def reverse_video(self, output_path):
        """Videoyu geriye sarar (reverse)"""
        if self.video_path is None:
            return False
        
        try:
            # Video özelliklerini al
            temp_cap = cv2.VideoCapture(self.video_path)
            if not temp_cap.isOpened():
                return False
            
            fps = temp_cap.get(cv2.CAP_PROP_FPS)
            width = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Tüm frame'leri oku ve depola
            frames = []
            while True:
                ret, frame = temp_cap.read()
                if not ret:
                    break
                frames.append(frame)
            
            temp_cap.release()
            
            if len(frames) == 0:
                return False
            
            # Video writer oluştur
            fourcc = cv2.VideoWriter_fourcc(*self.get_codec_fourcc())
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # Frame'leri ters sırada yaz
            for frame in reversed(frames):
                out.write(frame)
            
            out.release()
            return True
        except:
            return False
    
    def add_second_counter(self, frame):
        """Saniye sayacı ekle (i % fps == 0 ile)"""
        try:
            h, w = frame.shape[:2]
            text = f"Saniye: {self.second_counter}"
            cv2.putText(frame, text, (w - 200, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        except:
            pass
        
        return frame
    
    def set_second_counter(self, enabled):
        """Saniye sayacını ayarla"""
        self.second_counter_enabled = enabled
        if enabled:
            self.second_counter = 0  # Sayaç sıfırla
    
    def clip_video(self, start_time, end_time, output_path):
        """Videoyu belirtilen zaman aralığında keser"""
        if self.video_path is None:
            return False
        
        # Video özelliklerini al
        temp_cap = cv2.VideoCapture(self.video_path)
        if not temp_cap.isOpened():
            return False
        
        fps = temp_cap.get(cv2.CAP_PROP_FPS)
        width = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Başlangıç ve bitiş frame'lerini hesapla
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        # Video writer oluştur (codec seçimi ile)
        fourcc = cv2.VideoWriter_fourcc(*self.get_codec_fourcc())
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Başlangıç frame'ine git
        temp_cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frame_count = start_frame
        while frame_count <= end_frame:
            ret, frame = temp_cap.read()
            if not ret:
                break
            
            # Zaman damgası ekle
            current_time = frame_count / fps
            minutes = int(current_time // 60)
            seconds = int(current_time % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            cv2.putText(frame, time_str, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            out.write(frame)
            frame_count += 1
        
        out.release()
        temp_cap.release()
        return True
    
    def release(self):
        """Kaynakları serbest bırakır"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.original_image = None
        self.is_image_mode = False
        self.video_path = None

