import time,rclpy,numpy as np,cv2
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import Image
rclpy.init(); n=Node('grab'); f={}; c=[]
def cam(m): f['cam']=m; c.append(time.time())
n.create_subscription(Image,'/camera/image_raw',cam,Q); n.create_subscription(Image,'/lane_controller/debug/image',lambda m:f.__setitem__('lane',m),Q)
e=time.time()+7
while time.time()<e: rclpy.spin_once(n,timeout_sec=.05)
for k,m in f.items():
    a=np.frombuffer(bytes(m.data),np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
    cv2.imwrite(f'/tmp/{k}.jpg',a if m.encoding=='bgr8' else a[:,:,::-1]); print(k,m.width,m.height)
print('камера к/с %.1f'%((len(c)-1)/(c[-1]-c[0])) if len(c)>2 else 'кадров нет')
