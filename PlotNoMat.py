#
# plot histograms of reflecting particles with no material intersections, made by HistNoMat.
# Opposite charge distributions are overlaid, with the second charge normalized to the area of the first
#
import os
from matplotlib import pyplot as plt
import numpy as np
import HistUtil
import FitFunctions

class PlotNoMat(object):
    # histogram keys written by HistNoMat (saved as /NoMat<key>/<particle name>)
    Keys = ["UpTQ","DnTQ","UpFitCon","DnFitCon","UpNHits","DnNHits","UpNStraws","DnNStraws",
            "UpMom","DnMom","UpDeltaMom","DnDeltaMom",
            "UpMatFit",
            "UpMomRes","DnMomRes","UpDeltaTime","DnDeltaTime"]

    def __init__(self,savefile,pdg=11):
        self.SaveFile = savefile
        # particle type: absolute PDG code (11=electron, 13=muon).  Must match what was given to HistNoMat
        PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}
        # charge -> PDG code; for leptons a positive PDG code means negative charge
        self.Charges = [-1,1]
        self.ChargeName = { -1:PDGNames[abs(pdg)], 1:PDGNames[-abs(pdg)] }
        self.H = {}
        for q in self.Charges:
            self.H[q] = { key : HistUtil.load_hist(key,label=self.ChargeName[q],file=savefile) for key in self.Keys }
            # momentum pulls are optional, as files made before they were added don't have them
            for key in ["UpMomPull","DnMomPull"]:
                try:
                    self.H[q][key] = HistUtil.load_hist(key,label=self.ChargeName[q],file=savefile)
                except KeyError:
                    pass

    def Overlay(self,key,axis,legloc="upper right"):
        # overlay the 2 charges for histogram 'key'.  The first charge is drawn as-is, the others are scaled to its area
        ref = self.H[self.Charges[0]][key]
        refint = HistUtil.integral(ref)
        drawn = {} # charge -> (line color, scale factor)
        for q in self.Charges:
            h = self.H[q][key]
            hint = HistUtil.integral(h)
            scale = refint/hint if (hint > 0 and q != self.Charges[0]) else 1.0
            label = f"{self.ChargeName[q]} N={hint:.0f}"
            if scale != 1.0:
                label += f" (x{scale:.3g})"
            if hint > 0:
                label += f", mean={HistUtil.mean(h):.3g}, RMS={HistUtil.RMS(h):.3g}"
            art = axis.stairs(h.view()*scale,h.axes[0].edges,label=label)
            drawn[q] = (art.get_edgecolor(),scale)
        # title without the leading particle name, as both charges are shown
        title = getattr(ref,'title',"")
        pname = self.ChargeName[self.Charges[0]]
        if title.startswith(pname):
            title = title[len(pname):].strip()
        axis.set_title(title)
        axis.set_xlabel(ref.axes[0].label)
        axis.legend(loc=legloc,fontsize="small")
        return drawn

    def FitDSCB(self,key,axis,drawn,textx=0.98,texty=0.86):
        # fit each charge's (unscaled) histogram to a Double-Sided Crystal Ball, then draw the
        # fit curve with the same scale and color as the overlaid histogram, and print the parameters
        dscb = FitFunctions.DSCB()
        results = {}
        for q in self.Charges:
            h = self.H[q][key]
            if HistUtil.integral(h) <= 0:
                continue
            color, scale = drawn[q]
            try:
                params, cov = HistUtil.fit(h,dscb)
            except (RuntimeError,ValueError) as err:
                print("DSCB fit of",key,self.ChargeName[q],"failed:",err)
                continue
            results[q] = (params,cov)
            edges = h.axes[0].edges
            x = np.linspace(edges[0],edges[-1],500)
            axis.plot(x,scale*dscb.fxn(x,*params),color=color,linestyle='--')
            errs = np.sqrt(np.diag(cov))
            lines = [f"{self.ChargeName[q]} {dscb.name()}"]
            lines += [f"{n} = {p:.3g} $\\pm$ {e:.2g}" for n,p,e in zip(dscb.pname[1:],params[1:],errs[1:])]
            axis.text(textx,texty,"\n".join(lines),transform=axis.transAxes,ha="right",va="top",fontsize="small",color=color)
            texty -= 0.04*(len(lines)+0.5)
        return results

    def PlotQuality(self):
        fig, axs = plt.subplots(2,4,layout='constrained', figsize=(20,10))
        for irow,ud in enumerate(["Up","Dn"]):
            self.Overlay(ud+"NHits",axs[irow,0])
            self.Overlay(ud+"NStraws",axs[irow,1])
            self.Overlay(ud+"FitCon",axs[irow,2])
            self.Overlay(ud+"TQ",axs[irow,3],legloc="upper left")

    def PlotMomentum(self):
        fig, (upMom, dnMom) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpMom",upMom)
        self.Overlay("DnMom",dnMom)

    def PlotDeltaMomentum(self):
        fig, (upDMom, dnDMom) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        for key,axis in [("UpDeltaMom",upDMom),("DnDeltaMom",dnDMom)]:
            drawn = self.Overlay(key,axis,legloc="upper left")
            self.FitDSCB(key,axis,drawn)

    def PlotMomRes(self):
        fig, (upMomRes, dnMomRes) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpMomRes",upMomRes)
        self.Overlay("DnMomRes",dnMomRes)

    def PlotMomPull(self):
        # momentum pull ((reco-MC)/fit error) at the comparison surface, with DSCB fits for each charge
        if any(key not in self.H[q] for q in self.Charges for key in ["UpMomPull","DnMomPull"]):
            print("No momentum pull histograms in",self.SaveFile,": rerun HistNoMat to make them")
            return
        fig, (upPull, dnPull) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        for key,axis in [("UpMomPull",upPull),("DnMomPull",dnPull)]:
            drawn = self.Overlay(key,axis,legloc="upper left")
            self.FitDSCB(key,axis,drawn)

    def PlotUpstreamMat(self):
        fig, axs = plt.subplots(1,1,layout='constrained', figsize=(5,5))
        self.Overlay("UpMatFit",axs,legloc="upper left")

    def PlotTime(self):
        fig, (upTime, dnTime) = plt.subplots(1,2,layout='constrained', figsize=(10,5))
        self.Overlay("UpDeltaTime",upTime)
        self.Overlay("DnDeltaTime",dnTime)

    def PlotAll(self):
        self.PlotQuality()
        self.PlotMomentum()
        self.PlotDeltaMomentum()
        self.PlotMomRes()
        self.PlotMomPull()
        self.PlotUpstreamMat()
        self.PlotTime()

    def SavePlots(self,rootdir,dirname=None):
        # save the output of all Plot* functions as .png files in rootdir/dirname.
        # dirname defaults to the name of the histogram file, without extension
        if dirname is None:
            dirname = os.path.splitext(os.path.basename(self.SaveFile))[0]
        return HistUtil.save_plots(self,rootdir,dirname)
