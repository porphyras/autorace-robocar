import sys,os,json,math,numpy as np,cv2,rosbag2_py
from concurrent.futures import ThreadPoolExecutor
from rclpy.serialization import deserialize_message as D
from rosidl_runtime_py.utilities import get_message
b,o=sys.argv[1:3]; os.makedirs(o,exist_ok=True); cv2.setNumThreads(1)
r=rosbag2_py.SequentialReader(); r.open(rosbag2_py.StorageOptions(uri=b,storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
T={t.name:get_message(t.type) for t in r.get_all_topics_and_types()}; f=open(o+'/log.jsonl','w'); t0=None; n=0; ex=ThreadPoolExecutor(6); fu=[]
def save(d,p):
    m=D(d,T['/camera/image_raw']); cv2.imwrite(p,np.frombuffer(bytes(m.data),np.uint8).reshape(480,640,3),[1,88])
while r.has_next():
    k,d,t=r.read_next(); t0=t0 or t; s=round((t-t0)/1e9,3)
    if k=='/camera/image_raw':
        fu.append(ex.submit(save,d,f'{o}/f_{s:07.2f}.jpg'))
        if len(fu)>60: fu.pop(0).result()
        continue
    m=D(d,T[k]); v=None
    if k=='/odom': q=m.pose.pose.orientation; v=[m.pose.pose.position.x,m.pose.pose.position.y,math.atan2(2*q.w*q.z,1-2*q.z*q.z),m.twist.twist.linear.x,m.twist.twist.angular.z]
    elif k in('/cmd_vel','/lane/cmd_vel'): v=[m.twist.linear.x,m.twist.angular.z]
    elif k=='/lane_controller/telemetry': v=[m.vector.x,m.vector.y,m.vector.z]
    elif k=='/scan': v=[round(m.angle_min,4),round(m.angle_increment,6)]+[round(x,3) if math.isfinite(x) else 0 for x in m.ranges]
    elif k=='/ap/imu/experimental/data': v=[m.angular_velocity.z]
    elif hasattr(m,'data'): v=m.data
    if v is not None: f.write(json.dumps([s,k,v])+'\n')
[x.result() for x in fu]; print(o,len(os.listdir(o)))
