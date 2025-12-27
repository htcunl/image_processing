"""
Controller: Model ve View arasındaki bağlantıyı yönetir
MVC mimarisinin kontrol katmanı
"""
from PyQt6.QtCore import QTimer, QObject
from PyQt6.QtWidgets import QFileDialog, QMessageBox
from model import VideoModel
from view import VideoView
import cv2
from datetime import datetime

# Font mapping
FONT_MAP = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX
]


class VideoController(QObject):
    """Video işleme kontrolcüsü - MVC bağlantısı"""
    
    def __init__(self, model: VideoModel, view: VideoView):
        super().__init__()
        self.model = model
        self.view = view
        
        # Video akışı için timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # View sinyallerini bağla
        self.view.video_file_selected.connect(self.open_video_file)
        self.view.image_file_selected.connect(self.open_image_file)
        self.view.camera_opened.connect(self.open_camera)
        
        # Efekt değişikliklerini bağla (hem model'e hem de güncelleme için)
        self.view.blur_changed.connect(lambda v: (self.model.set_blur(v), self.update_frame_or_image()))
        self.view.brightness_changed.connect(lambda v: (self.model.set_brightness(v), self.update_frame_or_image()))
        self.view.contrast_changed.connect(lambda v: (self.model.set_contrast(v), self.update_frame_or_image()))
        self.view.saturation_changed.connect(lambda v: (self.model.set_saturation(v), self.update_frame_or_image()))
        self.view.rotation_changed.connect(lambda v: (self.model.set_rotation(v), self.update_frame_or_image()))
        self.view.flip_horizontal_changed.connect(lambda v: (self.model.set_flip_horizontal(v), self.update_frame_or_image()))
        self.view.flip_vertical_changed.connect(lambda v: (self.model.set_flip_vertical(v), self.update_frame_or_image()))
        self.view.grayscale_changed.connect(lambda v: (self.model.set_grayscale(v), self.update_frame_or_image()))
        self.view.sepia_changed.connect(lambda v: (self.model.set_sepia(v), self.update_frame_or_image()))
        self.view.sharpen_changed.connect(lambda v: (self.model.set_sharpen(v), self.update_frame_or_image()))
        self.view.edge_detection_changed.connect(lambda v: (self.model.set_edge_detection(v), self.update_frame_or_image()))
        self.view.face_detection_changed.connect(lambda v: (self.model.set_face_detection(v), self.update_frame_or_image()))
        self.view.timestamp_changed.connect(lambda v: (self.model.set_timestamp(v), self.update_frame_or_image()))
        self.view.roi_select_requested.connect(self.select_roi)
        self.view.roi_clear_requested.connect(lambda: (self.model.clear_roi(), self.update_frame_or_image()))
        self.view.color_filter_changed.connect(lambda enabled, ftype: (self.model.set_color_filter(enabled, ftype), self.update_frame_or_image()))
        self.view.drawing_mode_changed.connect(self.set_drawing_mode)
        self.view.drawing_clear_requested.connect(lambda: (self.model.clear_drawing(), self.update_frame_or_image()))
        self.view.drawing_point_added.connect(self.add_drawing_point)
        self.view.video_patch_set_requested.connect(self.set_video_patch)
        self.view.video_patch_clear_requested.connect(self.clear_video_patch)
        self.view.denoise_changed.connect(lambda v: (self.model.set_denoise(v), self.update_frame_or_image()))
        self.view.denoise_h_changed.connect(self.handle_denoise_h)
        self.view.denoise_h_color_changed.connect(self.handle_denoise_h_color)
        self.view.denoise_template_window_changed.connect(self.handle_denoise_template_window)
        self.view.denoise_search_window_changed.connect(self.handle_denoise_search_window)
        self.view.flip_flop_changed.connect(lambda v: (self.model.set_flip_flop(v), self.update_frame_or_image()))
        self.view.custom_text_changed.connect(self.handle_custom_text_change)
        self.view.video_patch_position_changed.connect(self.handle_patch_position)
        self.view.video_patch_scale_changed.connect(self.handle_patch_scale)
        self.view.custom_text_position_selected.connect(self.handle_custom_text_position)
        self.view.custom_text_font_scale_changed.connect(self.handle_custom_text_font_scale)
        self.view.custom_text_color_changed.connect(self.handle_custom_text_color)
        self.view.custom_text_font_changed.connect(self.handle_custom_text_font)
        self.view.custom_text_thickness_changed.connect(self.handle_custom_text_thickness)
        self.view.histogram_analysis_changed.connect(lambda v: (self.model.set_histogram_analysis(v), self.update_frame_or_image()))
        self.view.video_codec_changed.connect(self.model.set_video_codec)
        self.view.reverse_video_requested.connect(self.reverse_video)
        self.view.second_counter_changed.connect(lambda v: (self.model.set_second_counter(v), self.update_frame_or_image()))
        self.view.clip_video_requested.connect(self.clip_video)
        
        self.view.capture_requested.connect(self.capture_frame)
        self.view.save_video_requested.connect(self.save_video)
        self.view.reset_effects_requested.connect(self.reset_effects)
        self.view.stop_requested.connect(self.stop_video)
    
    def open_video_file(self, file_path):
        """Video dosyasını açar ve oynatmayı başlatır"""
        try:
            if not file_path or file_path == "":
                return
            
            # Önce timer'ı durdur
            if self.timer.isActive():
                self.timer.stop()
            
            if self.model.open_video(file_path):
                self.start_video()
            else:
                self.view.show_message("Hata", f"Video dosyası açılamadı: {file_path}", QMessageBox.Icon.Critical)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.show_message("Hata", f"Video açılırken hata oluştu: {str(e)}", QMessageBox.Icon.Critical)
    
    def open_camera(self, camera_index):
        """Kamerayı açar ve görüntülemeyi başlatır"""
        try:
            # Önce timer'ı durdur
            if self.timer.isActive():
                self.timer.stop()
            
            # Önce mevcut kaynakları kapat
            if self.model.cap is not None:
                try:
                    self.model.cap.release()
                except:
                    pass
                self.model.cap = None
            
            # Kamerayı aç
            if self.model.open_camera(camera_index):
                self.start_video()
            else:
                self.view.show_message("Hata", 
                    "Kamera açılamadı!\n\nLütfen kontrol edin:\n"
                    "- Kamera bilgisayara bağlı mı?\n"
                    "- Başka bir program kamera kullanıyor mu? (Skype, Teams, vb.)\n"
                    "- Kamera sürücüleri yüklü mü?\n"
                    "- Kameranın çalıştığından emin olun.",
                    QMessageBox.Icon.Critical)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.show_message("Hata", f"Kamera açılırken hata oluştu: {str(e)}", QMessageBox.Icon.Critical)
    
    def start_video(self):
        """Video oynatmayı başlatır (30 FPS)"""
        if not self.timer.isActive():
            self.timer.start(33)  # ~30 FPS (1000ms / 30 ≈ 33ms)
    
    def stop_video(self):
        """Video oynatmayı durdurur"""
        self.timer.stop()
        self.model.release()
        self.view.video_label.clear()
        self.view.video_label.setText("Video veya resim görüntüsü burada görünecek")
    
    def open_image_file(self, file_path):
        """Resim dosyasını açar ve gösterir"""
        try:
            if not file_path or file_path == "":
                return
            
            # Önce timer'ı durdur
            if self.timer.isActive():
                self.timer.stop()
            
            if self.model.open_image(file_path):
                # Resim modunda timer kullanmadan direkt göster
                frame = self.model.get_image_frame()
                if frame is not None:
                    self.view.display_frame(frame)
                    self.view.show_message("Başarılı", f"Resim açıldı: {file_path}")
                else:
                    self.view.show_message("Hata", "Resim işlenemedi!", QMessageBox.Icon.Critical)
            else:
                self.view.show_message("Hata", f"Resim dosyası açılamadı: {file_path}", QMessageBox.Icon.Critical)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.show_message("Hata", f"Resim açılırken hata oluştu: {str(e)}", QMessageBox.Icon.Critical)
    
    def reset_effects(self):
        """Tüm efektleri sıfırla"""
        self.model.reset_effects()
        # View'daki kontrolleri sıfırla
        self.view.blur_slider.setValue(0)
        self.view.brightness_slider.setValue(0)
        self.view.contrast_slider.setValue(100)
        self.view.saturation_slider.setValue(0)
        self.view.rotation_combo.setCurrentIndex(0)
        self.view.flip_horizontal_cb.setChecked(False)
        self.view.flip_vertical_cb.setChecked(False)
        self.view.grayscale_cb.setChecked(False)
        self.view.sepia_cb.setChecked(False)
        self.view.sharpen_cb.setChecked(False)
        self.view.edge_detection_cb.setChecked(False)
        self.view.face_detection_cb.setChecked(False)
        self.view.timestamp_cb.setChecked(False)
        self.view.drawing_cb.setChecked(False)
        self.view.color_filter_combo.setCurrentIndex(0)
        self.view.histogram_cb.setChecked(False)
        self.view.second_counter_cb.setChecked(False)
        self.view.custom_text_cb.setChecked(False)
        self.view.custom_text_input.clear()
        self.view.denoise_cb.setChecked(False)
        self.view.denoise_h_slider.setValue(30)  # 3.0
        self.view.denoise_h_color_slider.setValue(30)  # 3.0
        self.view.denoise_template_window_slider.setValue(7)
        self.view.denoise_search_window_slider.setValue(21)
        self.view.flip_flop_cb.setChecked(False)
        # Güncellenmiş frame'i göster
        self.update_frame_or_image()
    
    def update_frame_or_image(self):
        """Resim veya video frame'ini günceller"""
        try:
            if self.model.is_image_mode:
                frame = self.model.get_image_frame()
                if frame is not None:
                    self.view.display_frame(frame)
            else:
                frame = self.model.read_frame()
                if frame is not None:
                    self.view.display_frame(frame)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Frame güncelleme hatası: {e}")
    
    def update_frame(self):
        """Timer tarafından çağrılır - her frame'i günceller"""
        if self.model.is_image_mode:
            # Resim modunda timer çalışmasın
            self.timer.stop()
            return
        
        try:
            frame = self.model.read_frame()
            if frame is not None:
                self.view.display_frame(frame)
            else:
                # Frame okunamadıysa, kamera bağlantısı kopmuş olabilir veya video bitmiş olabilir
                if self.model.cap is not None:
                    try:
                        if not self.model.cap.isOpened():
                            # Kamera bağlantısı kesildi
                            self.timer.stop()
                            self.view.show_message("Uyarı", "Kamera bağlantısı kesildi!", QMessageBox.Icon.Warning)
                        elif self.model.video_path is not None:
                            # Video dosyası sonu - videoyu durdur
                            self.stop_video()
                    except:
                        pass
        except Exception as e:
            import traceback
            traceback.print_exc()
            # Hata durumunda timer'ı durdur
            if self.timer.isActive():
                self.timer.stop()
            print(f"Frame güncelleme hatası: {e}")
    
    def capture_frame(self):
        """Mevcut frame'i yakalar ve kaydeder"""
        if self.model.is_image_mode:
            frame = self.model.get_image_frame()
        else:
            frame = self.model.capture_frame()
        
        if frame is None:
            self.view.show_message("Uyarı", "Kaydedilecek görüntü bulunamadı!", QMessageBox.Icon.Warning)
            return
        
        # Kayıt için dosya adı oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path, _ = QFileDialog.getSaveFileName(
            self.view,
            "Resmi Kaydet",
            f"capture_{timestamp}.jpg",
            "Resim Dosyaları (*.jpg *.png *.bmp);;Tüm Dosyalar (*)"
        )
        
        if file_path:
            # Frame'i kaydet
            cv2.imwrite(file_path, frame)
            self.view.show_message("Başarılı", f"Resim kaydedildi: {file_path}")
    
    def save_video(self):
        """İşlenmiş videoyu kaydeder"""
        if self.model.is_image_mode:
            self.view.show_message("Uyarı", "Video kaydetme sadece video modunda kullanılabilir!", QMessageBox.Icon.Warning)
            return
        
        if self.model.cap is None:
            self.view.show_message("Uyarı", "Açık bir video yok!", QMessageBox.Icon.Warning)
            return
        
        # Kayıt için dosya adı oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path, _ = QFileDialog.getSaveFileName(
            self.view,
            "Videoyu Kaydet",
            f"video_{timestamp}.mp4",
            "Video Dosyaları (*.mp4 *.avi);;Tüm Dosyalar (*)"
        )
        
        if not file_path:
            return
        
        # Video özelliklerini al
        fps, width, height = self.model.get_video_properties()
        if fps is None:
            self.view.show_message("Hata", "Video özellikleri alınamadı!", QMessageBox.Icon.Critical)
            return
        
        # Video writer oluştur (codec seçimi ile)
        fourcc_code = self.model.get_codec_fourcc()
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))
        
        # Video pozisyonunu başa al
        self.model.reset_video_position()
        
        # Video oynatmayı durdur
        was_playing = self.timer.isActive()
        if was_playing:
            self.timer.stop()
        
        # Tüm frame'leri işle ve kaydet
        frame_count = 0
        while True:
            frame = self.model.read_frame()
            if frame is None:
                break
            out.write(frame)
            frame_count += 1
            
            # İlerlemeyi göster (her 30 frame'de bir)
            if frame_count % 30 == 0:
                self.view.show_message("Bilgi", f"İşleniyor... {frame_count} frame kaydedildi", QMessageBox.Icon.Information)
        
        out.release()
        self.model.reset_video_position()
        
        # Video oynatma devam ediyorsa tekrar başlat
        if was_playing:
            self.start_video()
        
        self.view.show_message("Başarılı", f"Video kaydedildi: {file_path}\nToplam {frame_count} frame işlendi")
    
    def select_roi(self):
        """ROI seçimi yapar"""
        if self.model.is_image_mode:
            frame = self.model.get_image_frame()
        else:
            # Video modunda mevcut frame'i al
            frame = self.model.capture_frame()
            if frame is None:
                # Frame yoksa video'dan oku
                if self.model.cap is not None:
                    was_playing = self.timer.isActive()
                    if was_playing:
                        self.timer.stop()
                    frame = self.model.read_frame()
                    if frame is None:
                        self.view.show_message("Uyarı", "Frame okunamadı!", QMessageBox.Icon.Warning)
                        return
        if frame is None:
            self.view.show_message("Uyarı", "Görüntü bulunamadı!", QMessageBox.Icon.Warning)
            return
        
        # ROI seçimi için OpenCV penceresi aç
        roi = cv2.selectROI("ROI Seç - Seçim yaptıktan sonra SPACE veya ENTER'a basın", frame)
        cv2.destroyAllWindows()
        
        if roi[2] > 0 and roi[3] > 0:  # Genişlik ve yükseklik 0'dan büyükse
            x, y, w, h = roi
            self.model.set_roi(x, y, w, h)
            self.update_frame_or_image()
            self.view.show_message("Bilgi", f"ROI seçildi: ({x}, {y}, {w}, {h})")
        else:
            self.model.clear_roi()
            self.update_frame_or_image()
    
    def clip_video(self, start_time, end_time):
        """Videoyu keser"""
        if self.model.is_image_mode:
            self.view.show_message("Uyarı", "Video kesme sadece video modunda kullanılabilir!", QMessageBox.Icon.Warning)
            return
        
        if self.model.video_path is None:
            self.view.show_message("Uyarı", "Açık bir video yok!", QMessageBox.Icon.Warning)
            return
        
        if start_time >= end_time:
            self.view.show_message("Uyarı", "Başlangıç zamanı bitiş zamanından küçük olmalıdır!", QMessageBox.Icon.Warning)
            return
        
        # Kayıt için dosya adı oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path, _ = QFileDialog.getSaveFileName(
            self.view,
            "Kesilen Videoyu Kaydet",
            f"clip_{timestamp}.avi",
            "Video Dosyaları (*.avi *.mp4);;Tüm Dosyalar (*)"
        )
        
        if file_path:
            # Video kesme işlemi
            was_playing = self.timer.isActive()
            if was_playing:
                self.timer.stop()
            
            if self.model.clip_video(start_time, end_time, file_path):
                self.view.show_message("Başarılı", f"Video kesildi ve kaydedildi: {file_path}")
            else:
                self.view.show_message("Hata", "Video kesme başarısız oldu!", QMessageBox.Icon.Critical)
    
    def set_drawing_mode(self, enabled):
        """Çizim modunu ayarla"""
        self.model.set_drawing(enabled)
        self.view.set_drawing_mode(enabled)
        self.update_frame_or_image()
    
    def add_drawing_point(self, x, y):
        """Çizim noktası ekle"""
        self.model.add_drawing_point(x, y)
        self.update_frame_or_image()
    
    def set_video_patch(self, source_path, x, y, w, h):
        """Video yamalama ayarla - kaynak ROI seçimi"""
        # View'dan seçilen patch source'u al
        if hasattr(self.view, 'selected_patch_source') and self.view.selected_patch_source:
            source_path = self.view.selected_patch_source
        
        if not source_path or source_path == "":
            self.view.show_message("Uyarı", "Önce kaynak video/resim seçin!", QMessageBox.Icon.Warning)
            return
        
        # Patch kaynak video/resim'den frame al
        patch_frame = None
        is_image = source_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))
        
        if is_image:
            patch_frame = cv2.imread(source_path)
            if patch_frame is None:
                self.view.show_message("Hata", "Kaynak resim açılamadı!", QMessageBox.Icon.Critical)
                return
        else:
            patch_cap = cv2.VideoCapture(source_path)
            if not patch_cap.isOpened():
                self.view.show_message("Hata", "Kaynak video açılamadı!", QMessageBox.Icon.Critical)
                return
            patch_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, patch_frame = patch_cap.read()
            patch_cap.release()
            if not ret or patch_frame is None:
                self.view.show_message("Hata", "Kaynak video'dan frame okunamadı!", QMessageBox.Icon.Critical)
                return
        
        # Video oynatmayı geçici olarak durdur
        was_playing = False
        if not self.model.is_image_mode and self.timer.isActive():
            was_playing = True
            self.timer.stop()
        
        roi = cv2.selectROI("Patch ROI Seç - Kaynak Videodan/Resimden", patch_frame)
        cv2.destroyAllWindows()
        
        # Video oynatmayı tekrar başlat
        if was_playing:
            self.start_video()
        
        if roi[2] > 0 and roi[3] > 0:
            px, py, pw, ph = roi
            # Mevcut target position ve scale'i koru
            current_target = getattr(self.model, 'patch_target_position', None)
            current_scale = getattr(self.model, 'patch_scale', 1.0)
            # Slider'dan mevcut scale değerini al
            if hasattr(self.view, 'patch_scale_slider'):
                slider_value = self.view.patch_scale_slider.value()
                current_scale = slider_value / 100.0
            self.model.set_video_patch(True, source_path, (px, py, pw, ph), current_target, current_scale)
            self.view.show_message("Bilgi", "Yamalama kaynak ROI seçildi! Şimdi hedef konumu seçin.")
            self.update_frame_or_image()
        else:
            self.model.set_video_patch(False, None, None, None, 1.0)
            self.view.show_message("Uyarı", "Geçerli bir ROI seçilmedi!", QMessageBox.Icon.Warning)
    
    def clear_video_patch(self):
        """Video yamalamayı temizle"""
        self.model.set_video_patch(False, None, None, None, 1.0)
        self.view.patch_scale_slider.setValue(100)  # Scale'i 1.0'a sıfırla
        self.update_frame_or_image()
    
    def handle_patch_position(self, x, y):
        """Yama hedef konumunu ayarla (sürükleme ile)"""
        try:
            current_source = self.model.patch_source_path
            current_roi = self.model.patch_roi
            current_scale = getattr(self.model, 'patch_scale', 1.0)
            
            # Eğer kaynak ve ROI seçilmişse, yamayı aktif et
            if current_source and current_roi:
                self.model.set_video_patch(True, current_source, current_roi, (x, y), current_scale)
                self.update_frame_or_image()
            # Eğer henüz kaynak/ROI seçilmemişse, sessizce çık (mesaj gösterme - sürükleme sırasında çok fazla event olabilir)
        except Exception as e:
            pass  # Hataları sessizce yok say (sürükleme sırasında çok fazla event olabilir)
    
    def handle_patch_scale(self, scale_value):
        """Yama ölçeğini ayarla"""
        try:
            # Scale değeri zaten float olarak geliyor (0.1 - 5.0 arası)
            current_source = self.model.patch_source_path
            current_roi = self.model.patch_roi
            current_target = getattr(self.model, 'patch_target_position', None)
            
            # Eğer kaynak ve ROI seçilmişse, ölçeği uygula
            if current_source and current_roi:
                # Scale değerini 0.1-5.0 aralığında sınırla
                scale_value = max(0.1, min(5.0, float(scale_value)))
                self.model.set_video_patch(True, current_source, current_roi, current_target, scale_value)
                self.update_frame_or_image()
            # Eğer henüz kaynak/ROI seçilmemişse, hiçbir şey yapma (sessizce çık)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.show_message("Hata", f"Yama ölçeği ayarlanırken hata: {str(e)}", QMessageBox.Icon.Critical)
    
    def handle_custom_text_change(self, enabled, text):
        """Özel metin ayarlarını model'e iletir ve frame'i günceller."""
        try:
            # Konum seçilmemişse, mevcut konumu koru
            current_position = self.model.custom_text_position if hasattr(self.model, 'custom_text_position') else None
            self.model.set_custom_text(enabled, text, current_position)
            self.update_frame_or_image()
        except Exception as e:
            self.view.show_message("Hata", f"Özel metin ayarlanırken hata: {str(e)}", QMessageBox.Icon.Critical)
    
    def handle_custom_text_position(self, x, y):
        """Özel metin konumunu ayarlar"""
        try:
            current_text = self.model.custom_text if hasattr(self.model, 'custom_text') else ""
            current_enabled = self.model.custom_text_enabled if hasattr(self.model, 'custom_text_enabled') else False
            self.model.set_custom_text(current_enabled, current_text, (x, y))
            self.update_frame_or_image()
        except Exception as e:
            self.view.show_message("Hata", f"Metin konumu ayarlanırken hata: {str(e)}", QMessageBox.Icon.Critical)
    
    def handle_custom_text_font_scale(self, font_scale):
        """Özel metin font boyutunu ayarlar"""
        try:
            self.model.set_custom_text_properties(font_scale=font_scale)
            self.update_frame_or_image()
        except Exception as e:
            pass  # Hataları sessizce yok say
    
    def handle_custom_text_color(self, b, g, r):
        """Özel metin rengini ayarlar (BGR)"""
        try:
            self.model.set_custom_text_properties(color=(b, g, r))
            self.update_frame_or_image()
        except Exception as e:
            pass  # Hataları sessizce yok say
    
    def handle_custom_text_font(self, font_index):
        """Özel metin font tipini ayarlar"""
        try:
            if 0 <= font_index < len(FONT_MAP):
                self.model.set_custom_text_properties(font=FONT_MAP[font_index])
                self.update_frame_or_image()
        except Exception as e:
            pass  # Hataları sessizce yok say
    
    def handle_custom_text_thickness(self, thickness):
        """Özel metin kalınlığını ayarlar"""
        try:
            self.model.set_custom_text_properties(thickness=thickness)
            self.update_frame_or_image()
        except Exception as e:
            pass  # Hataları sessizce yok say
    
    def handle_denoise_h(self, h_value):
        """Denoise filter gücünü ayarlar"""
        try:
            self.model.set_denoise(self.model.denoise_enabled, h=h_value)
            self.update_frame_or_image()
        except Exception as e:
            pass
    
    def handle_denoise_h_color(self, h_color_value):
        """Denoise renk filtre gücünü ayarlar"""
        try:
            self.model.set_denoise(self.model.denoise_enabled, h_color=h_color_value)
            self.update_frame_or_image()
        except Exception as e:
            pass
    
    def handle_denoise_template_window(self, template_window):
        """Denoise şablon pencere boyutunu ayarlar"""
        try:
            self.model.set_denoise(self.model.denoise_enabled, template_window=template_window)
            self.update_frame_or_image()
        except Exception as e:
            pass
    
    def handle_denoise_search_window(self, search_window):
        """Denoise arama pencere boyutunu ayarlar"""
        try:
            self.model.set_denoise(self.model.denoise_enabled, search_window=search_window)
            self.update_frame_or_image()
        except Exception as e:
            pass
    
    def reverse_video(self):
        """Videoyu geriye sarar"""
        if self.model.is_image_mode:
            self.view.show_message("Uyarı", "Video geriye sarma sadece video modunda kullanılabilir!", QMessageBox.Icon.Warning)
            return
        
        if self.model.video_path is None:
            self.view.show_message("Uyarı", "Açık bir video yok!", QMessageBox.Icon.Warning)
            return
        
        # Kayıt için dosya adı oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path, _ = QFileDialog.getSaveFileName(
            self.view,
            "Geriye Sarılmış Videoyu Kaydet",
            f"reverse_{timestamp}.mp4",
            "Video Dosyaları (*.mp4 *.avi);;Tüm Dosyalar (*)"
        )
        
        if file_path:
            # Video oynatmayı durdur
            was_playing = self.timer.isActive()
            if was_playing:
                self.timer.stop()
            
            if self.model.reverse_video(file_path):
                self.view.show_message("Başarılı", f"Video geriye sarıldı ve kaydedildi: {file_path}")
            else:
                self.view.show_message("Hata", "Video geriye sarma başarısız oldu!", QMessageBox.Icon.Critical)
            
            # Video oynatmayı tekrar başlat
            if was_playing:
                self.start_video()

