"""
View: GUI arayüzü
PyQt6 ile kullanıcı arayüzünü yönetir
"""
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QSlider, QFileDialog, QMessageBox,
                             QGroupBox, QFrame, QCheckBox, QComboBox, QScrollArea,
                             QLineEdit, QSpinBox)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QCursor
import cv2
import numpy as np


class VideoView(QMainWindow):
    """Video ve resim görüntüleme ve kontrol arayüzü"""
    
    # Sinyaller
    video_file_selected = pyqtSignal(str)
    image_file_selected = pyqtSignal(str)
    camera_opened = pyqtSignal(int)
    blur_changed = pyqtSignal(int)
    brightness_changed = pyqtSignal(int)
    contrast_changed = pyqtSignal(int)
    saturation_changed = pyqtSignal(int)
    rotation_changed = pyqtSignal(int)
    flip_horizontal_changed = pyqtSignal(bool)
    flip_vertical_changed = pyqtSignal(bool)
    grayscale_changed = pyqtSignal(bool)
    sepia_changed = pyqtSignal(bool)
    sharpen_changed = pyqtSignal(bool)
    edge_detection_changed = pyqtSignal(bool)
    face_detection_changed = pyqtSignal(bool)
    timestamp_changed = pyqtSignal(bool)
    roi_select_requested = pyqtSignal()
    roi_clear_requested = pyqtSignal()
    color_filter_changed = pyqtSignal(bool, int)
    drawing_mode_changed = pyqtSignal(bool)
    drawing_clear_requested = pyqtSignal()
    drawing_point_added = pyqtSignal(int, int)  # x, y koordinatları
    clip_video_requested = pyqtSignal(float, float)
    video_patch_set_requested = pyqtSignal(str, int, int, int, int)  # source_path, x, y, w, h
    video_patch_position_changed = pyqtSignal(int, int)  # x, y koordinatları (sürükleme ile)
    video_patch_scale_changed = pyqtSignal(float)  # scale değeri
    video_patch_clear_requested = pyqtSignal()
    denoise_changed = pyqtSignal(bool)
    denoise_h_changed = pyqtSignal(float)
    denoise_h_color_changed = pyqtSignal(float)
    denoise_template_window_changed = pyqtSignal(int)
    denoise_search_window_changed = pyqtSignal(int)
    flip_flop_changed = pyqtSignal(bool)
    custom_text_changed = pyqtSignal(bool, str)  # enabled, text
    custom_text_position_selected = pyqtSignal(int, int)  # x, y koordinatları
    custom_text_font_scale_changed = pyqtSignal(float)  # font_scale
    custom_text_color_changed = pyqtSignal(int, int, int)  # B, G, R
    custom_text_font_changed = pyqtSignal(int)  # font index
    custom_text_thickness_changed = pyqtSignal(int)  # thickness
    histogram_analysis_changed = pyqtSignal(bool)
    video_codec_changed = pyqtSignal(str)  # 'XVID', 'AVI1', 'H264'
    reverse_video_requested = pyqtSignal()
    second_counter_changed = pyqtSignal(bool)
    capture_requested = pyqtSignal()
    save_video_requested = pyqtSignal()
    reset_effects_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Kullanıcı arayüzünü oluşturur"""
        self.setWindowTitle("Video ve Resim Editörü")
        self.setGeometry(50, 50, 1200, 900)
        
        # Merkez widget ve scroll area
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Ana layout
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Video/Resim görüntüleme alanı
        display_group = QGroupBox("Görüntü")
        display_layout = QVBoxLayout()
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(900, 500)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; border: 2px solid gray;")
        self.video_label.setText("Video veya resim görüntüsü burada görünecek")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMouseTracking(True)
        self.video_label.mousePressEvent = self.on_label_mouse_press
        self.video_label.mouseMoveEvent = self.on_label_mouse_move
        
        # Çizim için gerekli değişkenler
        self.current_pixmap = None
        self.current_frame_size = None  # (width, height) - gerçek frame boyutu
        self.drawing_mode = False
        self.text_position_selection_mode = False  # Metin konumu seçim modu
        self.patch_drag_mode = False  # Yama sürükleme modu
        
        display_layout.addWidget(self.video_label)
        display_group.setLayout(display_layout)
        main_layout.addWidget(display_group)
        
        # Dosya kontrolleri
        file_group = QGroupBox("Dosya İşlemleri")
        file_layout = QHBoxLayout()
        
        self.open_video_btn = QPushButton("Video Dosyası Aç")
        self.open_video_btn.clicked.connect(self.open_video_file)
        self.open_image_btn = QPushButton("Resim Dosyası Aç")
        self.open_image_btn.clicked.connect(self.open_image_file)
        self.open_camera_btn = QPushButton("Kamera Aç")
        self.open_camera_btn.clicked.connect(lambda: self.camera_opened.emit(0))
        self.stop_btn = QPushButton("Durdur")
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.capture_btn = QPushButton("Resim Kaydet")
        self.capture_btn.clicked.connect(self.capture_requested.emit)
        self.save_video_btn = QPushButton("Video Kaydet")
        self.save_video_btn.clicked.connect(self.save_video_requested.emit)
        self.reset_btn = QPushButton("Efektleri Sıfırla")
        self.reset_btn.clicked.connect(self.reset_effects_requested.emit)
        
        file_layout.addWidget(self.open_video_btn)
        file_layout.addWidget(self.open_image_btn)
        file_layout.addWidget(self.open_camera_btn)
        file_layout.addWidget(self.stop_btn)
        file_layout.addWidget(self.capture_btn)
        file_layout.addWidget(self.save_video_btn)
        file_layout.addWidget(self.reset_btn)
        file_layout.addStretch()
        
        file_group.setLayout(file_layout)
        main_layout.addWidget(file_group)
        
        # Scroll area for effects
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(350)
        
        effects_widget = QWidget()
        effects_layout = QVBoxLayout()
        effects_widget.setLayout(effects_layout)
        
        # Temel Efektler
        basic_group = QGroupBox("Temel Efektler")
        basic_layout = QVBoxLayout()
        
        # Bulanıklık
        blur_layout = QHBoxLayout()
        blur_label = QLabel("Bulanıklık:")
        blur_label.setFixedWidth(120)
        self.blur_value_label = QLabel("0")
        self.blur_value_label.setFixedWidth(30)
        self.blur_slider = QSlider(Qt.Orientation.Horizontal)
        self.blur_slider.setMinimum(0)
        self.blur_slider.setMaximum(20)
        self.blur_slider.setValue(0)
        self.blur_slider.valueChanged.connect(lambda v: (self.blur_changed.emit(v), self.blur_value_label.setText(str(v))))
        blur_layout.addWidget(blur_label)
        blur_layout.addWidget(self.blur_slider)
        blur_layout.addWidget(self.blur_value_label)
        basic_layout.addLayout(blur_layout)
        
        # Parlaklık
        brightness_layout = QHBoxLayout()
        brightness_label = QLabel("Parlaklık:")
        brightness_label.setFixedWidth(120)
        self.brightness_value_label = QLabel("0")
        self.brightness_value_label.setFixedWidth(30)
        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setMinimum(-100)
        self.brightness_slider.setMaximum(100)
        self.brightness_slider.setValue(0)
        self.brightness_slider.valueChanged.connect(lambda v: (self.brightness_changed.emit(v), self.brightness_value_label.setText(str(v))))
        brightness_layout.addWidget(brightness_label)
        brightness_layout.addWidget(self.brightness_slider)
        brightness_layout.addWidget(self.brightness_value_label)
        basic_layout.addLayout(brightness_layout)
        
        # Kontrast
        contrast_layout = QHBoxLayout()
        contrast_label = QLabel("Kontrast:")
        contrast_label.setFixedWidth(120)
        self.contrast_value_label = QLabel("100")
        self.contrast_value_label.setFixedWidth(30)
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setMinimum(10)
        self.contrast_slider.setMaximum(300)
        self.contrast_slider.setValue(100)
        self.contrast_slider.valueChanged.connect(lambda v: (self.contrast_changed.emit(v), self.contrast_value_label.setText(str(v))))
        contrast_layout.addWidget(contrast_label)
        contrast_layout.addWidget(self.contrast_slider)
        contrast_layout.addWidget(self.contrast_value_label)
        basic_layout.addLayout(contrast_layout)
        
        # Doygunluk
        saturation_layout = QHBoxLayout()
        saturation_label = QLabel("Doygunluk:")
        saturation_label.setFixedWidth(120)
        self.saturation_value_label = QLabel("0")
        self.saturation_value_label.setFixedWidth(30)
        self.saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self.saturation_slider.setMinimum(-100)
        self.saturation_slider.setMaximum(100)
        self.saturation_slider.setValue(0)
        self.saturation_slider.valueChanged.connect(lambda v: (self.saturation_changed.emit(v), self.saturation_value_label.setText(str(v))))
        saturation_layout.addWidget(saturation_label)
        saturation_layout.addWidget(self.saturation_slider)
        saturation_layout.addWidget(self.saturation_value_label)
        basic_layout.addLayout(saturation_layout)
        
        basic_group.setLayout(basic_layout)
        effects_layout.addWidget(basic_group)
        
        # Dönüşüm Efektleri
        transform_group = QGroupBox("Dönüşüm Efektleri")
        transform_layout = QVBoxLayout()
        
        # Rotasyon
        rotation_layout = QHBoxLayout()
        rotation_label = QLabel("Rotasyon:")
        rotation_label.setFixedWidth(120)
        self.rotation_combo = QComboBox()
        self.rotation_combo.addItems(["0°", "90°", "180°", "270°"])
        self.rotation_combo.currentIndexChanged.connect(lambda idx: self.rotation_changed.emit(idx * 90))
        rotation_layout.addWidget(rotation_label)
        rotation_layout.addWidget(self.rotation_combo)
        rotation_layout.addStretch()
        transform_layout.addLayout(rotation_layout)
        
        # Flip
        flip_layout = QHBoxLayout()
        self.flip_horizontal_cb = QCheckBox("Yatay Çevir")
        self.flip_horizontal_cb.toggled.connect(self.flip_horizontal_changed.emit)
        self.flip_vertical_cb = QCheckBox("Dikey Çevir")
        self.flip_vertical_cb.toggled.connect(self.flip_vertical_changed.emit)
        flip_layout.addWidget(self.flip_horizontal_cb)
        flip_layout.addWidget(self.flip_vertical_cb)
        self.flip_flop_cb = QCheckBox("Flip-Flop (Alternatif Çevirme)")
        self.flip_flop_cb.toggled.connect(self.flip_flop_changed.emit)
        flip_layout.addWidget(self.flip_flop_cb)
        flip_layout.addStretch()
        transform_layout.addLayout(flip_layout)
        
        transform_group.setLayout(transform_layout)
        effects_layout.addWidget(transform_group)
        
        # Özel Efektler
        special_group = QGroupBox("Özel Efektler")
        special_layout = QVBoxLayout()
        
        effects_grid = QHBoxLayout()
        self.grayscale_cb = QCheckBox("Gri Tonlama")
        self.grayscale_cb.toggled.connect(self.grayscale_changed.emit)
        self.sepia_cb = QCheckBox("Sepia")
        self.sepia_cb.toggled.connect(self.sepia_changed.emit)
        self.sharpen_cb = QCheckBox("Keskinleştir")
        self.sharpen_cb.toggled.connect(self.sharpen_changed.emit)
        self.edge_detection_cb = QCheckBox("Kenar Tespiti")
        self.edge_detection_cb.toggled.connect(self.edge_detection_changed.emit)
        
        effects_grid.addWidget(self.grayscale_cb)
        effects_grid.addWidget(self.sepia_cb)
        effects_grid.addWidget(self.sharpen_cb)
        effects_grid.addWidget(self.edge_detection_cb)
        effects_grid.addStretch()
        
        special_group.setLayout(special_layout)
        special_layout.addLayout(effects_grid)
        effects_layout.addWidget(special_group)
        
        # Yüz Tespiti ve Sansürleme
        face_group = QGroupBox("Yüz Tespiti ve Sansürleme")
        face_layout = QVBoxLayout()
        
        face_options = QHBoxLayout()
        self.face_detection_cb = QCheckBox("Yüzleri Tespit Et ve Sansürle")
        self.face_detection_cb.toggled.connect(self.face_detection_changed.emit)
        face_options.addWidget(self.face_detection_cb)
        face_options.addStretch()
        
        face_group.setLayout(face_layout)
        face_layout.addLayout(face_options)
        effects_layout.addWidget(face_group)
        
        # Video İşlemleri
        video_ops_group = QGroupBox("Video İşlemleri")
        video_ops_layout = QVBoxLayout()
        
        # Zaman damgası
        timestamp_layout = QHBoxLayout()
        self.timestamp_cb = QCheckBox("Zaman Damgası Göster")
        self.timestamp_cb.toggled.connect(self.timestamp_changed.emit)
        timestamp_layout.addWidget(self.timestamp_cb)
        timestamp_layout.addStretch()
        video_ops_layout.addLayout(timestamp_layout)
        
        # ROI seçimi
        roi_layout = QHBoxLayout()
        self.roi_select_btn = QPushButton("ROI Seç (Bölge Seç)")
        self.roi_select_btn.clicked.connect(self.roi_select_requested.emit)
        self.roi_clear_btn = QPushButton("ROI Temizle")
        self.roi_clear_btn.clicked.connect(self.roi_clear_requested.emit)
        roi_layout.addWidget(self.roi_select_btn)
        roi_layout.addWidget(self.roi_clear_btn)
        roi_layout.addStretch()
        video_ops_layout.addLayout(roi_layout)
        
        # Video kesme
        clip_layout = QHBoxLayout()
        clip_layout.addWidget(QLabel("Başlangıç (sn):"))
        self.start_time_input = QSpinBox()
        self.start_time_input.setMinimum(0)
        self.start_time_input.setMaximum(99999)
        self.start_time_input.setValue(0)
        clip_layout.addWidget(self.start_time_input)
        
        clip_layout.addWidget(QLabel("Bitiş (sn):"))
        self.end_time_input = QSpinBox()
        self.end_time_input.setMinimum(0)
        self.end_time_input.setMaximum(99999)
        self.end_time_input.setValue(10)
        clip_layout.addWidget(self.end_time_input)
        
        self.clip_video_btn = QPushButton("Video Kes")
        self.clip_video_btn.clicked.connect(lambda: self.clip_video_requested.emit(
            self.start_time_input.value(), self.end_time_input.value()))
        clip_layout.addWidget(self.clip_video_btn)
        clip_layout.addStretch()
        video_ops_layout.addLayout(clip_layout)
        
        video_ops_group.setLayout(video_ops_layout)
        effects_layout.addWidget(video_ops_group)
        
        # Renk Filtreleri
        color_filter_group = QGroupBox("Renk Filtreleri")
        color_filter_layout = QHBoxLayout()
        color_filter_layout.addWidget(QLabel("Renk Filtresi:"))
        self.color_filter_combo = QComboBox()
        self.color_filter_combo.addItems(["Kapalı", "Kırmızı", "Yeşil", "Mavi"])
        self.color_filter_combo.currentIndexChanged.connect(
            lambda idx: self.color_filter_changed.emit(idx > 0, idx))
        color_filter_layout.addWidget(self.color_filter_combo)
        color_filter_layout.addStretch()
        color_filter_group.setLayout(color_filter_layout)
        effects_layout.addWidget(color_filter_group)
        
        # Çizim Modu
        drawing_group = QGroupBox("Çizim")
        drawing_layout = QVBoxLayout()
        
        drawing_options = QHBoxLayout()
        self.drawing_cb = QCheckBox("Çizim Modu Aktif")
        self.drawing_cb.toggled.connect(self.drawing_mode_changed.emit)
        self.drawing_clear_btn = QPushButton("Çizimi Temizle")
        self.drawing_clear_btn.clicked.connect(self.drawing_clear_requested.emit)
        drawing_options.addWidget(self.drawing_cb)
        drawing_options.addWidget(self.drawing_clear_btn)
        drawing_options.addStretch()
        
        drawing_group.setLayout(drawing_layout)
        drawing_layout.addLayout(drawing_options)
        effects_layout.addWidget(drawing_group)
        
        # Video/Resim Yamalama
        video_patch_group = QGroupBox("Video/Resim Yamalama")
        video_patch_layout = QVBoxLayout()
        
        patch_source_layout = QHBoxLayout()
        patch_source_layout.addWidget(QLabel("Kaynak Video/Resim:"))
        self.patch_source_btn = QPushButton("Kaynak Seç")
        patch_source_layout.addWidget(self.patch_source_btn)
        patch_source_layout.addStretch()
        video_patch_layout.addLayout(patch_source_layout)
        
        patch_roi_layout = QHBoxLayout()
        self.video_patch_set_btn = QPushButton("Kaynak ROI Seç")
        self.video_patch_set_btn.clicked.connect(self.select_patch_roi)
        patch_roi_layout.addWidget(self.video_patch_set_btn)
        patch_roi_layout.addStretch()
        video_patch_layout.addLayout(patch_roi_layout)
        
        patch_drag_layout = QHBoxLayout()
        self.video_patch_drag_cb = QCheckBox("Yamayı Sürükleyerek Yerleştir")
        patch_drag_layout.addWidget(self.video_patch_drag_cb)
        patch_drag_layout.addStretch()
        video_patch_layout.addLayout(patch_drag_layout)
        
        patch_scale_layout = QHBoxLayout()
        patch_scale_layout.addWidget(QLabel("Ölçek:"))
        self.patch_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.patch_scale_slider.setMinimum(10)  # 0.1
        self.patch_scale_slider.setMaximum(500)  # 5.0
        self.patch_scale_slider.setValue(100)  # 1.0
        self.patch_scale_label = QLabel("1.0")
        patch_scale_layout.addWidget(self.patch_scale_slider)
        patch_scale_layout.addWidget(self.patch_scale_label)
        video_patch_layout.addLayout(patch_scale_layout)
        
        patch_buttons_layout = QHBoxLayout()
        self.video_patch_clear_btn = QPushButton("Temizle")
        self.video_patch_clear_btn.clicked.connect(self.video_patch_clear_requested.emit)
        patch_buttons_layout.addWidget(self.video_patch_clear_btn)
        patch_buttons_layout.addStretch()
        video_patch_layout.addLayout(patch_buttons_layout)
        
        video_patch_group.setLayout(video_patch_layout)
        effects_layout.addWidget(video_patch_group)
        
        # Scale slider signal bağlantıları
        def update_scale(val):
            scale = val / 100.0
            self.patch_scale_label.setText(f"{scale:.2f}")
            self.video_patch_scale_changed.emit(scale)
        self.patch_scale_slider.valueChanged.connect(update_scale)
        self.patch_source_btn.clicked.connect(self.select_patch_source)
        self.video_patch_drag_cb.toggled.connect(self.set_patch_drag_mode)
        
        # Görüntü Filtreleme
        denoise_group = QGroupBox("Gürültü Filtreleme (Denoise)")
        denoise_layout = QVBoxLayout()
        
        denoise_enable_layout = QHBoxLayout()
        self.denoise_cb = QCheckBox("Gürültü Azaltma")
        denoise_enable_layout.addWidget(self.denoise_cb)
        denoise_enable_layout.addStretch()
        denoise_layout.addLayout(denoise_enable_layout)
        
        # Filter strength (h)
        denoise_h_layout = QHBoxLayout()
        denoise_h_layout.addWidget(QLabel("Filter Gücü (h):"))
        self.denoise_h_slider = QSlider(Qt.Orientation.Horizontal)
        self.denoise_h_slider.setMinimum(0)  # 0.0
        self.denoise_h_slider.setMaximum(300)  # 30.0
        self.denoise_h_slider.setValue(30)  # 3.0
        self.denoise_h_label = QLabel("3.0")
        denoise_h_layout.addWidget(self.denoise_h_slider)
        denoise_h_layout.addWidget(self.denoise_h_label)
        denoise_h_layout.addStretch()
        denoise_layout.addLayout(denoise_h_layout)
        
        # Color filter strength (hColor)
        denoise_hcolor_layout = QHBoxLayout()
        denoise_hcolor_layout.addWidget(QLabel("Renk Filtre Gücü:"))
        self.denoise_h_color_slider = QSlider(Qt.Orientation.Horizontal)
        self.denoise_h_color_slider.setMinimum(0)  # 0.0
        self.denoise_h_color_slider.setMaximum(300)  # 30.0
        self.denoise_h_color_slider.setValue(30)  # 3.0
        self.denoise_h_color_label = QLabel("3.0")
        denoise_hcolor_layout.addWidget(self.denoise_h_color_slider)
        denoise_hcolor_layout.addWidget(self.denoise_h_color_label)
        denoise_hcolor_layout.addStretch()
        denoise_layout.addLayout(denoise_hcolor_layout)
        
        # Template window size
        denoise_template_layout = QHBoxLayout()
        denoise_template_layout.addWidget(QLabel("Şablon Pencere:"))
        self.denoise_template_window_slider = QSlider(Qt.Orientation.Horizontal)
        self.denoise_template_window_slider.setMinimum(3)
        self.denoise_template_window_slider.setMaximum(21)
        self.denoise_template_window_slider.setValue(7)
        self.denoise_template_window_slider.setSingleStep(2)  # Tek sayılar için
        self.denoise_template_window_label = QLabel("7")
        denoise_template_layout.addWidget(self.denoise_template_window_slider)
        denoise_template_layout.addWidget(self.denoise_template_window_label)
        denoise_template_layout.addStretch()
        denoise_layout.addLayout(denoise_template_layout)
        
        # Search window size
        denoise_search_layout = QHBoxLayout()
        denoise_search_layout.addWidget(QLabel("Arama Pencere:"))
        self.denoise_search_window_slider = QSlider(Qt.Orientation.Horizontal)
        self.denoise_search_window_slider.setMinimum(5)
        self.denoise_search_window_slider.setMaximum(31)
        self.denoise_search_window_slider.setValue(21)
        self.denoise_search_window_slider.setSingleStep(2)  # Tek sayılar için
        self.denoise_search_window_label = QLabel("21")
        denoise_search_layout.addWidget(self.denoise_search_window_slider)
        denoise_search_layout.addWidget(self.denoise_search_window_label)
        denoise_search_layout.addStretch()
        denoise_layout.addLayout(denoise_search_layout)
        
        denoise_group.setLayout(denoise_layout)
        effects_layout.addWidget(denoise_group)
        
        # Denoise signal bağlantıları
        def update_denoise_h(val):
            h_val = val / 10.0
            self.denoise_h_label.setText(f"{h_val:.1f}")
            self.denoise_h_changed.emit(h_val)
        
        def update_denoise_h_color(val):
            h_color_val = val / 10.0
            self.denoise_h_color_label.setText(f"{h_color_val:.1f}")
            self.denoise_h_color_changed.emit(h_color_val)
        
        def update_denoise_template(val):
            # Tek sayı yap
            if val % 2 == 0:
                val += 1
                self.denoise_template_window_slider.setValue(val)
            self.denoise_template_window_label.setText(str(val))
            self.denoise_template_window_changed.emit(val)
        
        def update_denoise_search(val):
            # Tek sayı yap
            if val % 2 == 0:
                val += 1
                self.denoise_search_window_slider.setValue(val)
            self.denoise_search_window_label.setText(str(val))
            self.denoise_search_window_changed.emit(val)
        
        self.denoise_cb.toggled.connect(self.denoise_changed.emit)
        self.denoise_h_slider.valueChanged.connect(update_denoise_h)
        self.denoise_h_color_slider.valueChanged.connect(update_denoise_h_color)
        self.denoise_template_window_slider.valueChanged.connect(update_denoise_template)
        self.denoise_search_window_slider.valueChanged.connect(update_denoise_search)
        
        # Özel Metin Ekleme (İstediğimiz Konuma)
        custom_text_group = QGroupBox("Özel Metin Ekleme")
        custom_text_layout = QVBoxLayout()
        
        custom_text_options = QHBoxLayout()
        self.custom_text_cb = QCheckBox("Aktif")
        custom_text_options.addWidget(self.custom_text_cb)
        custom_text_options.addWidget(QLabel("Metin:"))
        self.custom_text_input = QLineEdit()
        self.custom_text_input.setPlaceholderText("Metin girin...")
        custom_text_options.addWidget(self.custom_text_input)
        custom_text_options.addStretch()
        custom_text_layout.addLayout(custom_text_options)
        
        custom_text_buttons = QHBoxLayout()
        self.select_text_position_btn = QPushButton("Konum Seç (Tıklayın)")
        custom_text_buttons.addWidget(self.select_text_position_btn)
        custom_text_buttons.addStretch()
        custom_text_layout.addLayout(custom_text_buttons)
        
        # Font boyutu
        font_size_layout = QHBoxLayout()
        font_size_layout.addWidget(QLabel("Boyut:"))
        self.custom_text_font_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.custom_text_font_scale_slider.setMinimum(10)  # 0.1
        self.custom_text_font_scale_slider.setMaximum(500)  # 5.0
        self.custom_text_font_scale_slider.setValue(100)  # 1.0
        self.custom_text_font_scale_label = QLabel("1.0")
        font_size_layout.addWidget(self.custom_text_font_scale_slider)
        font_size_layout.addWidget(self.custom_text_font_scale_label)
        font_size_layout.addStretch()
        custom_text_layout.addLayout(font_size_layout)
        
        # Renk (B, G, R)
        color_layout_b = QHBoxLayout()
        color_layout_b.addWidget(QLabel("Mavi (B):"))
        self.custom_text_color_b_slider = QSlider(Qt.Orientation.Horizontal)
        self.custom_text_color_b_slider.setMinimum(0)
        self.custom_text_color_b_slider.setMaximum(255)
        self.custom_text_color_b_slider.setValue(255)
        self.custom_text_color_b_label = QLabel("255")
        color_layout_b.addWidget(self.custom_text_color_b_slider)
        color_layout_b.addWidget(self.custom_text_color_b_label)
        color_layout_b.addStretch()
        custom_text_layout.addLayout(color_layout_b)
        
        color_layout_g = QHBoxLayout()
        color_layout_g.addWidget(QLabel("Yeşil (G):"))
        self.custom_text_color_g_slider = QSlider(Qt.Orientation.Horizontal)
        self.custom_text_color_g_slider.setMinimum(0)
        self.custom_text_color_g_slider.setMaximum(255)
        self.custom_text_color_g_slider.setValue(255)
        self.custom_text_color_g_label = QLabel("255")
        color_layout_g.addWidget(self.custom_text_color_g_slider)
        color_layout_g.addWidget(self.custom_text_color_g_label)
        color_layout_g.addStretch()
        custom_text_layout.addLayout(color_layout_g)
        
        color_layout_r = QHBoxLayout()
        color_layout_r.addWidget(QLabel("Kırmızı (R):"))
        self.custom_text_color_r_slider = QSlider(Qt.Orientation.Horizontal)
        self.custom_text_color_r_slider.setMinimum(0)
        self.custom_text_color_r_slider.setMaximum(255)
        self.custom_text_color_r_slider.setValue(0)
        self.custom_text_color_r_label = QLabel("0")
        color_layout_r.addWidget(self.custom_text_color_r_slider)
        color_layout_r.addWidget(self.custom_text_color_r_label)
        color_layout_r.addStretch()
        custom_text_layout.addLayout(color_layout_r)
        
        # Font tipi
        font_type_layout = QHBoxLayout()
        font_type_layout.addWidget(QLabel("Font:"))
        self.custom_text_font_combo = QComboBox()
        self.custom_text_font_combo.addItems([
            "SIMPLEX", "PLAIN", "DUPLEX", "COMPLEX", 
            "TRIPLEX", "COMPLEX_SMALL", "SCRIPT_SIMPLEX", "SCRIPT_COMPLEX"
        ])
        font_type_layout.addWidget(self.custom_text_font_combo)
        font_type_layout.addStretch()
        custom_text_layout.addLayout(font_type_layout)
        
        # Kalınlık
        thickness_layout = QHBoxLayout()
        thickness_layout.addWidget(QLabel("Kalınlık:"))
        self.custom_text_thickness_slider = QSlider(Qt.Orientation.Horizontal)
        self.custom_text_thickness_slider.setMinimum(1)
        self.custom_text_thickness_slider.setMaximum(10)
        self.custom_text_thickness_slider.setValue(2)
        self.custom_text_thickness_label = QLabel("2")
        thickness_layout.addWidget(self.custom_text_thickness_slider)
        thickness_layout.addWidget(self.custom_text_thickness_label)
        thickness_layout.addStretch()
        custom_text_layout.addLayout(thickness_layout)
        
        custom_text_group.setLayout(custom_text_layout)
        effects_layout.addWidget(custom_text_group)
        
        # Custom text signal bağlantıları
        def update_custom_text():
            enabled = self.custom_text_cb.isChecked()
            text = self.custom_text_input.text()
            self.custom_text_changed.emit(enabled, text)
        
        def update_font_scale(val):
            scale = val / 100.0
            self.custom_text_font_scale_label.setText(f"{scale:.2f}")
            self.custom_text_font_scale_changed.emit(scale)
        
        def update_color_b(val):
            self.custom_text_color_b_label.setText(str(val))
            g = self.custom_text_color_g_slider.value()
            r = self.custom_text_color_r_slider.value()
            self.custom_text_color_changed.emit(val, g, r)
        
        def update_color_g(val):
            self.custom_text_color_g_label.setText(str(val))
            b = self.custom_text_color_b_slider.value()
            r = self.custom_text_color_r_slider.value()
            self.custom_text_color_changed.emit(b, val, r)
        
        def update_color_r(val):
            self.custom_text_color_r_label.setText(str(val))
            b = self.custom_text_color_b_slider.value()
            g = self.custom_text_color_g_slider.value()
            self.custom_text_color_changed.emit(b, g, val)
        
        def update_font_type(index):
            self.custom_text_font_changed.emit(index)
        
        def update_thickness(val):
            self.custom_text_thickness_label.setText(str(val))
            self.custom_text_thickness_changed.emit(val)
        
        self.custom_text_cb.toggled.connect(lambda enabled: update_custom_text())
        self.custom_text_input.textChanged.connect(update_custom_text)
        self.select_text_position_btn.clicked.connect(self.enable_text_position_selection)
        self.custom_text_font_scale_slider.valueChanged.connect(update_font_scale)
        self.custom_text_color_b_slider.valueChanged.connect(update_color_b)
        self.custom_text_color_g_slider.valueChanged.connect(update_color_g)
        self.custom_text_color_r_slider.valueChanged.connect(update_color_r)
        self.custom_text_font_combo.currentIndexChanged.connect(update_font_type)
        self.custom_text_thickness_slider.valueChanged.connect(update_thickness)
        
        # HSL Histogram Analizi
        histogram_group = QGroupBox("HSL Histogram Analizi")
        histogram_layout = QHBoxLayout()
        self.histogram_cb = QCheckBox("Histogram Analizi Aktif")
        self.histogram_cb.toggled.connect(self.histogram_analysis_changed.emit)
        histogram_layout.addWidget(self.histogram_cb)
        histogram_layout.addStretch()
        histogram_group.setLayout(histogram_layout)
        effects_layout.addWidget(histogram_group)
        
        # Saniye Sayacı
        second_counter_group = QGroupBox("Saniye Sayacı")
        second_counter_layout = QHBoxLayout()
        self.second_counter_cb = QCheckBox("Saniye Sayacı Göster")
        self.second_counter_cb.toggled.connect(self.second_counter_changed.emit)
        second_counter_layout.addWidget(self.second_counter_cb)
        second_counter_layout.addStretch()
        second_counter_group.setLayout(second_counter_layout)
        effects_layout.addWidget(second_counter_group)
        
        # Video Codec Seçimi
        codec_group = QGroupBox("Video Codec")
        codec_layout = QHBoxLayout()
        codec_layout.addWidget(QLabel("Codec:"))
        self.codec_combo = QComboBox()
        self.codec_combo.addItems(["XVID", "AVI1", "H264"])
        self.codec_combo.currentTextChanged.connect(self.video_codec_changed.emit)
        codec_layout.addWidget(self.codec_combo)
        codec_layout.addStretch()
        codec_group.setLayout(codec_layout)
        effects_layout.addWidget(codec_group)
        
        # Video Geriye Sarma
        reverse_group = QGroupBox("Video İşlemleri (Gelişmiş)")
        reverse_layout = QHBoxLayout()
        self.reverse_video_btn = QPushButton("Videoyu Geriye Sar")
        self.reverse_video_btn.clicked.connect(self.reverse_video_requested.emit)
        reverse_layout.addWidget(self.reverse_video_btn)
        reverse_layout.addStretch()
        reverse_group.setLayout(reverse_layout)
        effects_layout.addWidget(reverse_group)
        
        effects_layout.addStretch()
        scroll.setWidget(effects_widget)
        main_layout.addWidget(scroll)
        
        # Patch source için geçici değişken
        self.selected_patch_source = None
    
    def select_patch_roi(self):
        """Patch ROI seçimi için sinyal gönder"""
        if hasattr(self, 'selected_patch_source') and self.selected_patch_source:
            self.video_patch_set_requested.emit(self.selected_patch_source, 0, 0, 0, 0)
        else:
            self.show_message("Uyarı", "Önce kaynak video seçin!", QMessageBox.Icon.Warning)
    
    def open_video_file(self):
        """Video dosyası seçim dialogunu açar"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Video Dosyası Seç",
            "",
            "Video Dosyaları (*.mp4 *.avi *.mov *.mkv *.flv);;Tüm Dosyalar (*)"
        )
        if file_path:
            self.video_file_selected.emit(file_path)
    
    def open_image_file(self):
        """Resim dosyası seçim dialogunu açar"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Resim Dosyası Seç",
            "",
            "Resim Dosyaları (*.jpg *.jpeg *.png *.bmp *.tiff);;Tüm Dosyalar (*)"
        )
        if file_path:
            self.image_file_selected.emit(file_path)
    
    def display_frame(self, frame):
        """Frame'i QLabel'de gösterir"""
        try:
            if frame is None:
                return
            
            # Frame'in geçerli olup olmadığını kontrol et
            if frame.size == 0:
                return
            
            # BGR'den RGB'ye çevir (OpenCV BGR kullanır, Qt RGB kullanır)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Numpy array'den QImage oluştur
            h, w, ch = rgb_frame.shape
            self.current_frame_size = (w, h)  # Gerçek frame boyutunu sakla (width, height)
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # QLabel'e yerleştir
            pixmap = QPixmap.fromImage(qt_image)
            if self.video_label.size().width() > 0 and self.video_label.size().height() > 0:
                scaled_pixmap = pixmap.scaled(
                    self.video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
            else:
                scaled_pixmap = pixmap
            self.current_pixmap = scaled_pixmap
            self.video_label.setPixmap(scaled_pixmap)
        except Exception as e:
            print(f"Frame gösterim hatası: {e}")
            import traceback
            traceback.print_exc()
    
    def label_to_frame_coords(self, label_x, label_y):
        """QLabel koordinatlarını frame koordinatlarına çevirir"""
        if self.current_pixmap is None or self.current_frame_size is None:
            return None, None
        
        pixmap_size = self.current_pixmap.size()
        label_size = self.video_label.size()
        frame_w, frame_h = self.current_frame_size
        
        # Pixmap'in label içindeki konumunu bul (ortalanmış)
        pixmap_x = (label_size.width() - pixmap_size.width()) // 2
        pixmap_y = (label_size.height() - pixmap_size.height()) // 2
        
        # Label koordinatlarını pixmap koordinatlarına çevir
        pixmap_rel_x = label_x - pixmap_x
        pixmap_rel_y = label_y - pixmap_y
        
        # Pixmap sınırları içinde mi kontrol et
        if pixmap_rel_x < 0 or pixmap_rel_x >= pixmap_size.width():
            return None, None
        if pixmap_rel_y < 0 or pixmap_rel_y >= pixmap_size.height():
            return None, None
        
        # Pixmap koordinatlarını frame koordinatlarına ölçekle
        scale_x = frame_w / pixmap_size.width()
        scale_y = frame_h / pixmap_size.height()
        
        frame_x = int(pixmap_rel_x * scale_x)
        frame_y = int(pixmap_rel_y * scale_y)
        
        return frame_x, frame_y
    
    def on_label_mouse_press(self, event):
        """Mouse tıklama event'i"""
        if self.patch_drag_mode and event.button() == Qt.MouseButton.LeftButton:
            frame_x, frame_y = self.label_to_frame_coords(event.pos().x(), event.pos().y())
            if frame_x is not None and frame_y is not None:
                self.video_patch_position_changed.emit(frame_x, frame_y)
        elif self.text_position_selection_mode and event.button() == Qt.MouseButton.LeftButton:
            frame_x, frame_y = self.label_to_frame_coords(event.pos().x(), event.pos().y())
            if frame_x is not None and frame_y is not None:
                self.custom_text_position_selected.emit(frame_x, frame_y)
                self.text_position_selection_mode = False
                self.select_text_position_btn.setText("Konum Seç (Tıklayın)")
                self.video_label.setCursor(Qt.CursorShape.ArrowCursor)
        elif self.drawing_mode and event.button() == Qt.MouseButton.LeftButton:
            frame_x, frame_y = self.label_to_frame_coords(event.pos().x(), event.pos().y())
            if frame_x is not None and frame_y is not None:
                self.drawing_point_added.emit(frame_x, frame_y)
    
    def on_label_mouse_move(self, event):
        """Mouse hareket event'i - sürüklerken çizim veya yama"""
        if self.patch_drag_mode and event.buttons() & Qt.MouseButton.LeftButton:
            frame_x, frame_y = self.label_to_frame_coords(event.pos().x(), event.pos().y())
            if frame_x is not None and frame_y is not None:
                self.video_patch_position_changed.emit(frame_x, frame_y)
        elif self.drawing_mode and event.buttons() & Qt.MouseButton.LeftButton:
            frame_x, frame_y = self.label_to_frame_coords(event.pos().x(), event.pos().y())
            if frame_x is not None and frame_y is not None:
                self.drawing_point_added.emit(frame_x, frame_y)
    
    def set_drawing_mode(self, enabled):
        """Çizim modunu ayarla"""
        self.drawing_mode = enabled
        if enabled:
            self.video_label.setCursor(Qt.CursorShape.CrossCursor)
        elif self.patch_drag_mode:
            self.video_label.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.video_label.setCursor(Qt.CursorShape.ArrowCursor)
    
    def enable_text_position_selection(self):
        """Metin konumu seçim modunu aktifleştir"""
        self.text_position_selection_mode = True
        self.select_text_position_btn.setText("Tıklayarak Konum Seçin...")
        self.video_label.setCursor(Qt.CursorShape.CrossCursor)
        self.show_message("Bilgi", "Video üzerinde metni yerleştirmek istediğiniz yere tıklayın.", QMessageBox.Icon.Information)
    
    def set_patch_drag_mode(self, enabled):
        """Yama sürükleme modunu ayarla"""
        self.patch_drag_mode = enabled
        if enabled:
            if not self.drawing_mode:
                self.video_label.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            if not self.drawing_mode:
                self.video_label.setCursor(Qt.CursorShape.ArrowCursor)
    
    def update_patch_scale_label(self, value):
        """Yama ölçeği label'ını güncelle"""
        scale = value / 100.0
        self.patch_scale_label.setText(f"{scale:.2f}")
    
    def select_patch_source(self):
        """Patch için kaynak video/resim seç"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Patch Kaynak Video/Resim Seç",
            "",
            "Video/Resim Dosyaları (*.mp4 *.avi *.mov *.mkv *.flv *.jpg *.jpeg *.png *.bmp *.tiff);;Video Dosyaları (*.mp4 *.avi *.mov *.mkv *.flv);;Resim Dosyaları (*.jpg *.jpeg *.png *.bmp *.tiff);;Tüm Dosyalar (*)"
        )
        if file_path:
            self.selected_patch_source = file_path
    
    def show_message(self, title, message, icon=QMessageBox.Icon.Information):
        """Mesaj kutusu gösterir"""
        msg = QMessageBox(self)
        msg.setIcon(icon)
        msg.setWindowTitle(title)
        msg.setText(message)
        msg.exec()
