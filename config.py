import os

basedir = os.path.abspath(os.path.dirname(__file__))

class Config:

    SECRET_KEY = os.environ.get('SECRET_KEY', 'efe58921eb0d38ac27c33e59a01f1f2c298202b78922b08623d87318a92af83c53c4d7d31eb47d072ba5965aba7b69954a715ef0c9398fa8b14e153018125f70')
    DEBUG = os.environ.get('DEBUG', 'False').lower() in ('true', '1')

    SQLALCHEMY_DATABASE_URI = os.environ.get(
        'DATABASE_URL',
        'mysql+pymysql://username:password@localhost/smart_attendance'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    JWT_SECRET_KEY = os.environ.get('JWT_SECRET_KEY', 'e81cce50383cc554d3686ce93cd778770e177dae1060418e78b545e9cdccd902a24c4fabced08423988a8e5f4e4506f0393582fd4c599d3b18c87f16db4f88ee')
    UPLOAD_FOLDER = os.path.join(basedir, 'static', 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False

# خريطة لسهولة الاختيار
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig
}
