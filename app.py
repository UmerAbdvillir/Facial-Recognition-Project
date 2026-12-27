import json, tempfile, os
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

st.set_page_config(page_title='Custom Face Recognition',page_icon='🧑',layout='wide')

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,out_channels,3,stride,1,bias=False)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,3,1,1,bias=False)
        self.bn2=nn.BatchNorm2d(out_channels)
        self.shortcut=(nn.Sequential(nn.Conv2d(in_channels,out_channels,1,stride,bias=False),nn.BatchNorm2d(out_channels))
                       if stride!=1 or in_channels!=out_channels else nn.Identity())
    def forward(self,x):
        r=self.shortcut(x); x=F.relu(self.bn1(self.conv1(x))); x=self.bn2(self.conv2(x))
        return F.relu(x+r)

class FaceEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d(3,2,1))
        self.layer1=ResidualBlock(32,64,1); self.layer2=ResidualBlock(64,128,2); self.layer3=ResidualBlock(128,256,2)
        self.pool=nn.AdaptiveAvgPool2d(1); self.fc=nn.Linear(256,embedding_dim)
    def forward(self,x):
        x=self.stem(x); x=self.layer1(x); x=self.layer2(x); x=self.layer3(x)
        return F.normalize(self.fc(self.pool(x).flatten(1)),p=2,dim=1)

@st.cache_resource
def load_system():
    if not (ART/'face_embedding_model.pth').exists():
        raise FileNotFoundError('Model not found. Run the Colab notebook and copy its artifacts folder beside app.py.')
    config=json.loads((ART/'config.json').read_text())
    net=FaceEmbeddingNet(config['embedding_dim']).to(DEVICE)
    net.load_state_dict(torch.load(ART/'face_embedding_model.pth',map_location=DEVICE,weights_only=True))
    net.eval()
    gallery=np.load(ART/'gallery.npz',allow_pickle=True)
    names=gallery['names'].astype(str).tolist(); vectors=gallery['embeddings'].astype('float32')
    detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    transform=transforms.Compose([transforms.Resize((config['image_size'],config['image_size'])),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
    return net,config,names,vectors,detector,transform

net,CONFIG,GALLERY_NAMES,GALLERY_VECTORS,DETECTOR,TRANSFORM=load_system()
if 'extra_names' not in st.session_state:
    st.session_state.extra_names=[]; st.session_state.extra_vectors=[]

def get_face_boxes(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    boxes=DETECTOR.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(35,35))
    if len(boxes)==0:
        h,w=rgb.shape[:2]
        return [(0,0,w,h)]  # LFW images are already cropped face photographs.
    return sorted([(int(x),int(y),int(w),int(h)) for x,y,w,h in boxes],key=lambda b:b[2]*b[3],reverse=True)

def embed_crop(rgb):
    pil=Image.fromarray(rgb).convert('RGB')
    tensor=TRANSFORM(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): return net(tensor).cpu().numpy()[0]

def recognize_rgb(rgb, include_extras=True):
    boxes=get_face_boxes(rgb); output=rgb.copy(); results=[]
    names=GALLERY_NAMES + (st.session_state.extra_names if include_extras else [])
    vectors=GALLERY_VECTORS
    if include_extras and len(st.session_state.extra_vectors):
        vectors=np.vstack([vectors,np.stack(st.session_state.extra_vectors)])
    for x,y,w,h in boxes:
        crop=rgb[max(0,y):min(rgb.shape[0],y+h),max(0,x):min(rgb.shape[1],x+w)]
        if crop.size==0: continue
        emb=embed_crop(crop)
        distances=1-(vectors @ emb)
        best=int(np.argmin(distances)); distance=float(distances[best])
        if distance <= CONFIG['threshold']:
            label=names[best]; status='Recognized'
        else:
            label='Unknown'; status='Not matched'
        results.append({'name':label,'status':status,'distance':distance,'box':(x,y,w,h)})
        color=(30,180,60) if label!='Unknown' else (220,60,60)
        cv2.rectangle(output,(x,y),(x+w,y+h),color,2)
        cv2.putText(output,f'{label} | d={distance:.2f}',(x,max(20,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
    return output,results

st.title('Custom Face Recognition System')
st.caption('LFW dataset • Custom CNN embeddings • Triplet loss • PyTorch')
st.sidebar.markdown('### Model information')
st.sidebar.write('Device:',str(DEVICE))
st.sidebar.write('Gallery identities:',len(GALLERY_NAMES))
st.sidebar.write('Verification threshold:',round(CONFIG['threshold'],3))

tabs=st.tabs(['Image Recognition','Video Recognition','Webcam','Enrol New Person','Gallery','EDA & Results'])
with tabs[0]:
    st.subheader('Upload a face image')
    file=st.file_uploader('Choose JPG or PNG',type=['jpg','jpeg','png'],key='image_upload')
    if file:
        rgb=np.array(Image.open(file).convert('RGB'))
        marked,results=recognize_rgb(rgb)
        col1,col2=st.columns(2)
        with col1: st.image(rgb,caption='Original image',use_container_width=True)
        with col2: st.image(marked,caption='Recognition output',use_container_width=True)
        if results: st.dataframe([{k:v for k,v in r.items() if k!='box'} for r in results],use_container_width=True)
        else: st.warning('No face was detected.')
with tabs[1]:
    st.subheader('Upload a video')
    video=st.file_uploader('Choose MP4, AVI or MOV',type=['mp4','avi','mov'],key='video_upload')
    if video and st.button('Process video'):
        suffix=Path(video.name).suffix or '.mp4'
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp: tmp.write(video.read()); in_path=tmp.name
        cap=cv2.VideoCapture(in_path); fps=cap.get(cv2.CAP_PROP_FPS) or 20
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path=str(Path(tempfile.gettempdir())/'face_recognition_output.mp4')
        writer=cv2.VideoWriter(out_path,cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        progress=st.progress(0); total=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))); frame_no=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            if frame_no%3==0:
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); marked,_=recognize_rgb(rgb)
                frame=cv2.cvtColor(marked,cv2.COLOR_RGB2BGR)
            writer.write(frame); frame_no+=1
            if frame_no%10==0: progress.progress(min(frame_no/total,1.0))
        cap.release(); writer.release(); progress.progress(1.0)
        st.video(out_path)
        with open(out_path,'rb') as f: st.download_button('Download processed video',f,file_name='face_recognition_output.mp4',mime='video/mp4')
        os.remove(in_path)
with tabs[2]:
    st.subheader('Webcam capture')
    shot=st.camera_input('Take a picture')
    if shot:
        rgb=np.array(Image.open(shot).convert('RGB')); marked,results=recognize_rgb(rgb)
        st.image(marked,caption='Webcam recognition result',use_container_width=True)
        if results: st.write([{k:v for k,v in r.items() if k!='box'} for r in results])
with tabs[3]:
    st.subheader('Enrol a new person')
    st.write('Upload at least two clear photos of the same person. These are kept in this browser session only.')
    person=st.text_input('Person name')
    photos=st.file_uploader('Upload 2 or more photos',type=['jpg','jpeg','png'],accept_multiple_files=True,key='enrol_upload')
    if st.button('Create enrolment'):
        if not person.strip() or len(photos)<2: st.error('Enter a name and upload at least two images.')
        else:
            vectors=[]
            for photo in photos:
                rgb=np.array(Image.open(photo).convert('RGB')); boxes=get_face_boxes(rgb)
                x,y,w,h=boxes[0]; crop=rgb[y:y+h,x:x+w]
                vectors.append(embed_crop(crop))
            centroid=np.mean(vectors,axis=0); centroid=centroid/(np.linalg.norm(centroid)+1e-10)
            st.session_state.extra_names.append(person.strip())
            st.session_state.extra_vectors.append(centroid.astype('float32'))
            st.success(f'{person} added to the temporary gallery.')
with tabs[4]:
    st.subheader('Known identities')
    all_names=GALLERY_NAMES+st.session_state.extra_names
    st.metric('Total gallery identities',len(all_names))
    st.dataframe({'Identity':all_names},use_container_width=True)
with tabs[5]:
    st.subheader('Dataset EDA and model evaluation')
    for title,path in [('Images per identity',ART/'eda'/'identity_distribution.png'),('Top identities',ART/'eda'/'top_identities.png'),('Sample faces',ART/'eda'/'sample_faces.png'),('Dataset split',ART/'eda'/'dataset_split.png'),('Training history',ART/'evaluation'/'training_history.png'),('Confusion matrix',ART/'evaluation'/'confusion_matrix.png'),('ROC curve',ART/'evaluation'/'roc_curve.png')]:
        if path.exists(): st.image(str(path),caption=title,use_container_width=True)
    metric_path=ART/'test_metrics.json'
    if metric_path.exists():
        metrics=json.loads(metric_path.read_text())
        cols=st.columns(5)
        for col,key in zip(cols,['accuracy','precision','recall','f1_score','roc_auc']): col.metric(key.replace('_',' ').title(),f"{metrics[key]:.3f}")
        st.write('Selected threshold:',round(metrics['threshold'],4))
