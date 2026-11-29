#
# plot histograms of reflecting particles with no material intersections, made by HistNoMat.
# Opposite charge distributions are overlaid, with the second charge normalized to the area of the first
#
from matplotlib import pyplot as plt
import HistUtil

class PlotNoMat(object):
    # histogram keys written by HistNoMat (saved as /NoMat<key>/<particle name>)
    Keys = ["UpTQ","DnTQ","UpFitCon","DnFitCon","UpNHits","DnNHits",
            "UpMom","DnMom","UpDeltaMom","DnDeltaMom",
            "UpMatFit",
            "UpMomRes","DnMomRes","UpDeltaTime","DnDeltaTime"]

    def __init__(self,savefile,pdg=11):
        # particle type: absolute PDG code (11=electron, 13=muon).  Must match what was given to HistNoMat
        PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}
        # charge -> PDG code; for leptons a positive PDG code means negative charge
        self.Charges = [-1,1]
        self.ChargeName = { -1:PDGNames[abs(pdg)], 1:PDGNames[-abs(pdg)] }
        self.H = {}
        for q in self.Charges:
            self.H[q] = { key : HistUtil.load_hist(name="NoMat"+key,label=self.ChargeName[q],file=savefile) for key in self.Keys }

    def Overlay(self,key,axis,legloc="upper right"):
        # overlay the 2 charges for histogram 'key'.  The first charge is drawn as-is, the others are scaled to its area
        ref = self.H[self.Charges[0]][key]
        refint = HistUtil.integral(ref)
        for q in self.Charges:
            h = self.H[q][key]
            hint = HistUtil.integral(h)
            scale = refint/hint if (hint > 0 and q != self.Charges[0]) else 1.0
            label = f"{self.ChargeName[q]} N={hint:.0f}"
            if scale != 1.0:
                label += f" (x{scale:.3g})"
            if hint > 0:
                label += f", mean={HistUtil.mean(h):.3g}, RMS={HistUtil.RMS(h):.3g}"
            axis.stairs(h.view()*scale,h.axes[0].edges,label=label)
        # title without the leading particle name, as both charges are shown
        title = getattr(ref,'title',"")
        pname = self.ChargeName[self.Charges[0]]
        if title.startswith(pname):
            title = title[len(pname):].strip()
        axis.set_title(title)
        axis.set_xlabel(ref.axes[0].label)
        axis.legend(loc=legloc,fontsize="small")

    def PlotQuality(self):
        fig, axs = plt.subplots(2,3,layout='constrained', figsize=(15,10))
        for irow,ud in enumerate(["Up","Dn"]):
            self.Overlay(ud+"NHits",axs[irow,0])
            self.Overlay(ud+"FitCon",axs[irow,1])
            self.Overlay(ud+"TQ",axs[irow,2],legloc="upper left")

    def PlotMomentum(self):
        fig, (upMom, dnMom) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpMom",upMom)
        self.Overlay("DnMom",dnMom)

    def PlotDeltaMomentum(self):
        fig, (upDMom, dnDMom) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpDeltaMom",upDMom,legloc="upper left")
        self.Overlay("DnDeltaMom",dnDMom,legloc="upper left")

    def PlotMomRes(self):
        fig, (upMomRes, dnMomRes) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpMomRes",upMomRes)
        self.Overlay("DnMomRes",dnMomRes)

    def PlotUpstreamMat(self):
        fig, axs = plt.subplots(2,2,layout='constrained', figsize=(10,10))
        for key,axis in zip(["UpMatFit"],axs.flat):
            self.Overlay(key,axis,legloc="upper left")

    def PlotTime(self):
        fig, (upTime, dnTime) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpDeltaTime",upTime)
        self.Overlay("DnDeltaTime",dnTime)

    def PlotAll(self):
        self.PlotQuality()
        self.PlotMomentum()
        self.PlotDeltaMomentum()
        self.PlotMomRes()
        self.PlotUpstreamMat()
        self.PlotTime()
