import mysql.connector
import json
from datetime import datetime
from src.config import DB_CONFIG


class UnifiedDatabase:
    def __init__(self):
        self.config = DB_CONFIG

    def get_connection(self):
        """获取数据库连接"""
        try:
            conn = mysql.connector.connect(**self.config)
            return conn
        except mysql.connector.Error as e:
            print(f"❌ 数据库连接错误: {e}")
            return None

    def create_tables(self):
        """创建所有数据表"""
        conn = self.get_connection()
        if conn is None:
            return False

        cursor = None
        try:
            cursor = conn.cursor()

            # 创建统一预测记录表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    scene_name VARCHAR(50) NOT NULL,
                    input_data TEXT,
                    output_result TEXT,
                    confidence FLOAT,
                    file_data LONGBLOB,
                    file_name VARCHAR(255),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                )
            ''')

            conn.commit()
            print("✅ 统一预测表创建成功")
            return True

        except mysql.connector.Error as e:
            print(f"❌ 创建表错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def save_flower_prediction(self, filename, image_data, predicted_class, confidence):
        """保存花卉预测结果到统一表"""
        conn = None
        cursor = None
        try:
            confidence_float = float(confidence)

            conn = self.get_connection()
            if conn is None:
                return False

            cursor = conn.cursor()

            # 构建输入和输出数据的JSON
            input_data = json.dumps({"filename": filename})
            output_result = json.dumps({
                "predicted_class": predicted_class,
                "confidence": confidence_float,
                "all_classes": ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
            })

            cursor.execute('''
                INSERT INTO predictions 
                (scene_name, input_data, output_result, confidence, file_data, file_name)
                VALUES (%s, %s, %s, %s, %s, %s)
            ''', ("flowers", input_data, output_result, confidence_float, image_data, filename))

            conn.commit()
            print("✅ 花卉预测结果保存成功")
            return True
        except Exception as e:
            print(f"❌ 保存预测结果错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def get_flower_predictions(self):
        """从统一表获取花卉预测历史"""
        conn = self.get_connection()
        if conn is None:
            return []

        cursor = None
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute('''
                SELECT id, file_name as filename, output_result, confidence, created_at
                FROM predictions 
                WHERE scene_name = 'flowers'
                ORDER BY created_at DESC
            ''')
            results = cursor.fetchall()

            # 解析JSON结果
            formatted_results = []
            for result in results:
                output_data = json.loads(result['output_result'])
                formatted_results.append({
                    'id': result['id'],
                    'filename': result['filename'],
                    'predicted_class': output_data['predicted_class'],
                    'confidence': result['confidence'],
                    'created_at': result['created_at']
                })

            return formatted_results
        except mysql.connector.Error as e:
            print(f"❌ 获取预测结果错误: {e}")
            return []
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    # 在 UnifiedDatabase 类中添加以下方法
    def save_fashion_prediction(self, filename, image_data, predicted_class, confidence):
        """保存时尚服饰预测结果到统一表"""
        conn = None
        cursor = None
        try:
            confidence_float = float(confidence)

            conn = self.get_connection()
            if conn is None:
                return False

            cursor = conn.cursor()

            # 构建输入和输出数据的JSON
            input_data = json.dumps({"filename": filename})
            output_result = json.dumps({
                "predicted_class": predicted_class,
                "confidence": confidence_float,
                "all_classes": ["T恤/上衣", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包包",
                                "短靴"]
            })

            cursor.execute('''
                INSERT INTO predictions 
                (scene_name, input_data, output_result, confidence, file_data, file_name)
                VALUES (%s, %s, %s, %s, %s, %s)
            ''', ("fashion", input_data, output_result, confidence_float, image_data, filename))

            conn.commit()
            print("✅ 时尚服饰预测结果保存成功")
            return True
        except Exception as e:
            print(f"❌ 保存预测结果错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def get_fashion_predictions(self):
        """从统一表获取时尚服饰预测历史"""
        conn = self.get_connection()
        if conn is None:
            return []

        cursor = None
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute('''
                SELECT id, file_name as filename, output_result, confidence, created_at
                FROM predictions 
                WHERE scene_name = 'fashion'
                ORDER BY created_at DESC
            ''')
            results = cursor.fetchall()

            # 解析JSON结果
            formatted_results = []
            for result in results:
                output_data = json.loads(result['output_result'])
                formatted_results.append({
                    'id': result['id'],
                    'filename': result['filename'],
                    'predicted_class': output_data['predicted_class'],
                    'confidence': result['confidence'],
                    'created_at': result['created_at']
                })

            return formatted_results
        except mysql.connector.Error as e:
            print(f"❌ 获取预测结果错误: {e}")
            return []
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def clear_fashion_predictions(self):
        """清空时尚服饰预测记录"""
        return self.clear_predictions_by_scene('fashion')


    def get_titanic_predictions(self):
        """获取Titanic预测历史"""
        return self.get_predictions_by_scene('titanic')

    def save_titanic_prediction(self, passenger_data, prediction_result):
        """保存Titanic预测结果"""
        return self.save_general_prediction(
            scene_name='titanic',
            input_data=passenger_data,
            output_result=prediction_result,
            confidence=prediction_result.get('confidence', 0.5)
        )

    def save_general_prediction(self, scene_name, input_data, output_result, confidence=None, file_data=None,
                                file_name=None):
        """通用方法：保存任意场景的预测结果"""
        conn = None
        cursor = None
        try:
            conn = self.get_connection()
            if conn is None:
                return False

            cursor = conn.cursor()

            # 序列化数据为JSON
            input_json = json.dumps(input_data) if input_data else None
            output_json = json.dumps(output_result) if output_result else None

            cursor.execute('''
                INSERT INTO predictions 
                (scene_name, input_data, output_result, confidence, file_data, file_name)
                VALUES (%s, %s, %s, %s, %s, %s)
            ''', (scene_name, input_json, output_json, confidence, file_data, file_name))

            conn.commit()
            print(f"✅ {scene_name}场景预测结果保存成功")
            return True
        except Exception as e:
            print(f"❌ 保存预测结果错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def get_predictions_by_scene(self, scene_name):
        """通用方法：获取指定场景的预测历史"""
        conn = self.get_connection()
        if conn is None:
            return []

        cursor = None
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute('''
                SELECT id, file_name, input_data, output_result, confidence, created_at
                FROM predictions 
                WHERE scene_name = %s
                ORDER BY created_at DESC
            ''', (scene_name,))
            return cursor.fetchall()
        except mysql.connector.Error as e:
            print(f"❌ 获取预测结果错误: {e}")
            return []
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def clear_predictions_by_scene(self, scene_name):
        """清空指定场景的所有预测记录"""
        conn = self.get_connection()
        if conn is None:
            return False

        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute('''
                DELETE FROM predictions 
                WHERE scene_name = %s
            ''', (scene_name,))

            affected_rows = cursor.rowcount
            conn.commit()
            print(f"✅ 已清空 {scene_name} 场景的 {affected_rows} 条记录")
            return True
        except mysql.connector.Error as e:
            print(f"❌ 清空预测记录错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def delete_predictions_by_ids(self, record_ids):
        """根据ID列表删除指定的预测记录"""
        if not record_ids:
            return False

        conn = self.get_connection()
        if conn is None:
            return False

        cursor = None
        try:
            cursor = conn.cursor()
            placeholders = ','.join(['%s'] * len(record_ids))
            query = f'''
                DELETE FROM predictions
                WHERE id IN ({placeholders})
            '''
            cursor.execute(query, tuple(record_ids))
            conn.commit()
            print(f"✅ 已删除 {cursor.rowcount} 条指定预测记录")
            return True
        except mysql.connector.Error as e:
            print(f"❌ 删除预测记录错误: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def delete_prediction_by_id(self, record_id):
        """删除单条预测记录"""
        return self.delete_predictions_by_ids([record_id])


# 为了兼容现有代码，创建 FlowerDatabase 包装类
class FlowerDatabase:
    def __init__(self):
        self.db = UnifiedDatabase()

    def get_all_predictions(self):
        """兼容性方法：获取花卉预测历史"""
        return self.db.get_flower_predictions()

    def save_prediction(self, filename, image_data, predicted_class, confidence):
        """兼容性方法：保存花卉预测结果"""
        return self.db.save_flower_prediction(filename, image_data, predicted_class, confidence)

    def clear_all_predictions(self):
        """清空所有花卉预测记录"""
        return self.db.clear_predictions_by_scene('flowers')


def init_database():
    """初始化数据库"""
    print("🗄️ 初始化数据库...")
    db = UnifiedDatabase()
    success = db.create_tables()
    if success:
        print("✅ 数据库初始化完成")
    else:
        print("❌ 数据库初始化失败")
    return db