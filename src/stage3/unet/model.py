"""Small ROI U-Net, optionally using a local ResNet18 encoder."""
import torch
from torch import nn
from torch.nn import functional as F


def conv_block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, encoder='tiny', base=16, encoder_weights=None):
        super().__init__()
        self.encoder_name=encoder
        if encoder=='resnet18':
            from torchvision.models import resnet18
            net=resnet18(weights=None)
            if encoder_weights:
                net.load_state_dict(torch.load(encoder_weights,map_location='cpu',weights_only=True))
            self.encoder=nn.ModuleList([nn.Sequential(net.conv1,net.bn1,net.relu),
                nn.Sequential(net.maxpool,net.layer1),net.layer2,net.layer3])
            channels=[64,64,128,256]
            self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        elif encoder=='tiny':
            channels=[base,base*2,base*4,base*8]
            self.encoder=nn.ModuleList([conv_block(3,channels[0]),*[
                nn.Sequential(nn.MaxPool2d(2),conv_block(a,b)) for a,b in zip(channels,channels[1:])]])
        else:
            raise ValueError(f'Unknown encoder {encoder}')
        self.decoder=nn.ModuleList(conv_block(a+b,b) for a,b in zip(channels[::-1],channels[-2::-1]))
        self.classifier=nn.Conv2d(channels[0],4,1)

    def forward(self,x):
        size=x.shape[-2:]
        if self.encoder_name=='resnet18':
            x=(x-self.mean)/self.std
        saved=[]
        for level in self.encoder:
            x=level(x)
            saved.append(x)
        for level,skip in zip(self.decoder,reversed(saved[:-1])):
            x=level(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],dim=1))
        x=self.classifier(x)
        return x if x.shape[-2:]==size else F.interpolate(x,size=size,mode='bilinear',align_corners=False)


def masked_loss(logits,masks,active):
    # Select channels before BCE, so unrelated classes cannot create false negatives.
    pred=logits[active].float()
    truth=masks[active].float()
    prob=pred.sigmoid()
    dice=(2*(prob*truth).sum(dim=(1,2))+1)/(prob.sum(dim=(1,2))+truth.sum(dim=(1,2))+1)
    return F.binary_cross_entropy_with_logits(pred,truth)+1-dice.mean()


def masks_from_logits(logits,threshold):
    masks=logits.sigmoid()>=threshold
    masks[:,1]&=masks[:,0]
    masks[:,3]&=masks[:,2]
    return masks
