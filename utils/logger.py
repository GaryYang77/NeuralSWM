import logging

# 配置logger
def create_logger():
    """配置logger，显示时间和代码行号"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # 如果已经有handler了，就不重复添加
    if logger.handlers:
        return logger
    
    # 创建formatter，包含时间、文件名、行号和消息
    formatter = logging.Formatter(
        '[%(asctime)s](%(filename)s:%(lineno)d): %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 创建console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # 添加handler到logger
    logger.addHandler(console_handler)
    
    return logger