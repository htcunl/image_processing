"""
Ana Uygulama: Video ve Resim Editörü
MVC mimarisini kullanarak PyQt6 ve OpenCV ile geliştirilmiş video/resim editörü
"""
import sys
from PyQt6.QtWidgets import QApplication
from model import VideoModel
from view import VideoView
from controller import VideoController


def main():
    """Ana uygulama fonksiyonu"""
    # PyQt6 uygulaması oluştur
    app = QApplication(sys.argv)
    
    # MVC bileşenlerini oluştur
    model = VideoModel()
    view = VideoView()
    controller = VideoController(model, view)
    
    # Ana pencereyi göster
    view.show()
    
    # Uygulamayı başlat
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

