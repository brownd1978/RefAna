#
# make and plot histograms of reflecting particles.
# Use HistReflections(momrange,pdg,sid) + Loop + Write to make histograms, and
# HistReflections.Load(savefile) + Plot* (or PlotAll, SavePlots) to plot them from a file
#
import os
import uproot
import awkward as ak
import behaviors
from matplotlib import pyplot as plt
import numpy as np
import SurfaceIds as SID
import h5py
import HistUtil
import FitFunctions

class HistReflections(object):
    # File format version, saved as an hdf5 file attribute.  Version 1 files (no attribute) have
    # the Upstream and Downstream DeltaTime labels swapped; Read corrects them
    Version = 2

    def __init__(self,momrange,pdg,sid):
        # PDG cods of signal and background particles
        self.PDG = pdg
        PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}
        self.PDGName = PDGNames[self.PDG]
        # setup cuts; these should be overrideable FIXME
        self.MinNHits = 15
        self.MinFitCon = 1.0e-6
        self.MaxDeltaT = 5.0 # nsec
        self.MomRange = momrange
        self.MinTQ = 0.2 # ANN output
        # Surface Ids
        self.SID = sid
        self.CompName = SID.SurfaceName(sid)
        # file the histograms were last read from or written to
        self.SaveFile = None
        # keys of histograms missing from the last file read
        self.Missing = set()
        # histogram definitions: key -> (saved name, saved label, bins, range, xlabel, title).
        # The saved name/label pairs define the hdf5 file format; don't change them
        P = self.PDGName
        at = " at "+self.CompName
        D = {}
        # fit quality
        for ud,udl in [("Up","Up"),("Dn","Down")]:
            D[ud+"TQ"] = ("H"+ud+"TQ",udl+" TrkQual",100,[0.0,1.0],"ANN Result",P+" Track Quality")
            D[ud+"FitCon"] = ("H"+ud+"FitCon",udl+" FitCon",100,[0.0,1.0],"Fit Consistency",P+" Fit Consistency")
            D[ud+"NHits"] = ("H"+ud+"NHits",udl+" NActive",100,[0.5,100.5],"N Hits",P+" Fit N Hits")
            D[ud+"NStraws"] = ("H"+ud+"NStraws",udl+" NStraws",100,[0.5,100.5],"N Straws",P+" Fit N Straws")
        # material intersections
        for key,label in [("NST","All ST"),("NIPA","All IPA"),("NSTTgt","Target ST"),("NIPATgt","Target IPA")]:
            D[key] = ("NInter",label,31,[-0.5,30.5],"N Intersections",P+" Material Intersections")
        # selections: key infix, saved label, upstream material title suffix
        sels = [("","All","All"),("Tgt","$N_{ST}$>0","Target"),("NoMat","No Material","No Material")]
        for ud,udl in [("Up","Upstream"),("Dn","Downstream")]:
            for sel,label,_ in sels:
                D[ud+sel+"Mom"] = (ud+"Mom",label,100,[40.0,220.0],"Fit Momentum (MeV)",P+" "+udl+" Momentum"+at)
                D[ud+"Delta"+sel+"Mom"] = (ud+"DeltaMom",label,150,[-10,5],"Downstream - Upstream Momentum (MeV)",P+" "+udl+" $\\Delta$ Momentum"+at)
            D[ud+"MomRes"] = (ud+"MomRes","All",150,[-3,3],"Reco-MC Momentum (MeV)",P+" "+udl+" Momentum Resolution"+at)
            D[ud+"MomPull"] = (ud+"MomPull","All",160,[-8,8],"(Reco-MC)/$\\sigma_{P}$",P+" "+udl+" Momentum Pull"+at)
            D[ud+"DeltaTime"] = ("DeltaTime",udl,100,[-8,8],"Downstream - Upstream time (ns)",P+" $\\Delta$ Time"+at)
        # upstream material effect: compare fit and extrapolation (upstream and downstream fits), and MC
        for sel,_,seltitle in sels:
            for comp in ["UpExtrap","DnExtrap","Fit","MC"]:
                key = "UpMat"+sel+comp
                D[key] = (key,comp,100,[-8,1],"$\\Delta$ Momentum (MeV)",P+" Upstream Material $\\Delta$ P"+at+" ("+seltitle+")")
        self.Defs = D
        self.H = { key : HistUtil.new_hist(name=n,label=l,bins=b,range=r,xlabel=x,title=t) for key,(n,l,b,r,x,t) in D.items() }

    @classmethod
    def Load(cls,savefile,pdg=11,sid=None,momrange=None):
        # create from a file written by Write.  pdg, sid and momrange are only used for booking:
        # titles and contents come from the file
        if sid is None:
            sid = SID.TT_Front()
        hr = cls(momrange,pdg,sid)
        hr.Read(savefile)
        return hr

    def Print(self):
        print("HistReflections, nhits =",self.MinNHits,"Mom Range",self.MomRange,"Comparison at",self.CompName,"PDG",self.PDGName)

    @staticmethod
    def fill(h,vals):
        # flatten any jagged structure before filling
        h.fill(ak.to_numpy(ak.flatten(vals,axis=None)))

    def Loop(self,files,treename):
        # global counts
        h = self.H
        NEvent = 0
        NGood = 0
        NMatch = 0
        NFinal = 0
        # append tree to files for uproot
        Files = [None]*len(files)
        for i in range(0,len(files)):
            Files[i] = files[i]+":"+treename
        ibatch = 0
        print("Processing batch ",end=' ')
        for batch,rep in uproot.iterate(Files,filter_name="/evtinfo|trk.trk|trksegs|trksegsmc|trkqual/i",report=True):
            print(ibatch,end=' ')
            ibatch = ibatch+1
            segs = batch['trksegs'] # track fit samples
            nhits = batch['trk.nactive']  # track N hits
            nstraws = batch['trk.nmatactive']  # track N active straws
            fitcon = batch['trk.fitcon']  # track fit consistency
            trkQual = batch['trkqual.result']  # track fit quality
            # Separate by upstream, downstream track
            upSegs = segs[:,0] # upstream track fits
            dnSegs = segs[:,1] # downstream track fits
            upFitCon = fitcon[:,0]
            dnFitCon = fitcon[:,1]
            upNhits = nhits[:,0]
            dnNhits = nhits[:,1]
            upNstraws = nstraws[:,0]
            dnNstraws = nstraws[:,1]
            upTQ = trkQual[:,0]
            dnTQ = trkQual[:,1]
            # MC
            trksegsmc = batch['trksegsmc']
            upSegsMC = trksegsmc[:,0]
            dnSegsMC = trksegsmc[:,1]
            # basic consistency test
            assert((len(upSegs) == len(dnSegs)) & (len(upSegs) == len(upNhits)) & (len(upNhits) == len(dnNhits)) & (len(upTQ) == len(dnTQ)) & (len(upTQ) == len(upSegs)) )
            NEvent += len(upSegs)

            # select based on fit quality
            upGoodFit = (upNhits >= self.MinNHits) & (upFitCon > self.MinFitCon) & (upTQ > self.MinTQ)
            dnGoodFit = (dnNhits >= self.MinNHits) & (dnFitCon > self.MinFitCon) & (dnTQ > self.MinTQ)
            NGood +=  ak.count_nonzero(upGoodFit & dnGoodFit)
            # select the segments of interest and require consistency
            updnseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() > 0.0) & upGoodFit
            dndnseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() > 0.0) & dnGoodFit
            upupseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() < 0.0) & upGoodFit
            dnupseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() < 0.0) & dnGoodFit
            updncnt = ak.sum(updnseg,axis=1)
            upupcnt = ak.sum(upupseg,axis=1)
            dnupcnt = ak.sum(dnupseg,axis=1)
            dndncnt = ak.sum(dndnseg,axis=1)
            assert((len(upupcnt) == len(updncnt)) & (len(dndncnt) == len(dnupcnt)) & (len(upupcnt) == len(dndncnt)))
            test = [1]*len(upupcnt)
            goodMatch = ((updncnt == dndncnt) & (updncnt == test) & (upupcnt == dnupcnt) & (upupcnt == test))
            NMatch +=  ak.count_nonzero(goodMatch)
            # time difference
            updnTime = upSegs[updnseg & goodMatch].time
            dndnTime = dnSegs[dndnseg & goodMatch].time
            upupTime = upSegs[upupseg & goodMatch].time
            dnupTime = dnSegs[dnupseg & goodMatch].time
            dnDeltaTime = dndnTime-updnTime
            upDeltaTime = dnupTime-upupTime
            self.fill(h["DnDeltaTime"],dnDeltaTime)
            self.fill(h["UpDeltaTime"],upDeltaTime)
            goodDeltaT = (abs(dnDeltaTime) < self.MaxDeltaT) & (abs(upDeltaTime) < self.MaxDeltaT)
            goodFinal = ak.any(goodMatch & goodDeltaT,highlevel=True, axis=1)
            NFinal +=  ak.count_nonzero(goodFinal)
            # extract properties to test
            updnMom = upSegs[updnseg & goodFinal].mom.magnitude()
            dndnMom = dnSegs[dndnseg & goodFinal].mom.magnitude()
            upupMom = upSegs[upupseg & goodFinal].mom.magnitude()
            dnupMom = dnSegs[dnupseg & goodFinal].mom.magnitude()
            # fit - extrapolated other fit
            dnDeltaMom = dndnMom - updnMom
            upDeltaMom = dnupMom - upupMom
            self.fill(h["UpMom"],updnMom)
            self.fill(h["DnMom"],dndnMom)
            self.fill(h["DnDeltaMom"],dnDeltaMom)
            self.fill(h["UpDeltaMom"],upDeltaMom)
            # upstream material effect
            upmatupextrap = updnMom - upupMom
            upmatdnextrap = dndnMom - dnupMom
            upmatfit = dndnMom - upupMom
            self.fill(h["UpMatUpExtrap"],upmatupextrap)
            self.fill(h["UpMatDnExtrap"],upmatdnextrap)
            self.fill(h["UpMatFit"],upmatfit)

            # count IPA and target intersections
            nfoil = ak.count_nonzero(upSegs.sid==SID.ST_Foils(),axis=1) + ak.count_nonzero(dnSegs.sid==SID.ST_Foils(),axis=1)
            self.fill(h["NST"],nfoil)
            nipa = ak.count_nonzero(upSegs.sid==SID.IPA(),axis=1) +  ak.count_nonzero(dnSegs.sid==SID.IPA(),axis=1)
            self.fill(h["NIPA"],nipa)
            # select fits
            hastgt = (nfoil>0)
            nomat = (nipa==0) & (nfoil==0)
            hasTgtInt = goodFinal & hastgt
            nfoiltgt = nfoil[hasTgtInt]
            self.fill(h["NSTTgt"],nfoiltgt)
            nipatgt = nipa[hasTgtInt]
            self.fill(h["NIPATgt"],nipatgt)
            updnTgtMom = updnMom[hasTgtInt]
            dndnTgtMom = dndnMom[hasTgtInt]
            upupTgtMom = upupMom[hasTgtInt]
            dnupTgtMom = dnupMom[hasTgtInt]
            self.fill(h["UpTgtMom"],updnTgtMom)
            self.fill(h["DnTgtMom"],dndnTgtMom)
            dndeltaTgtMom = dndnTgtMom - updnTgtMom
            updeltaTgtMom = dnupTgtMom - upupTgtMom
            self.fill(h["DnDeltaTgtMom"],dndeltaTgtMom)
            self.fill(h["UpDeltaTgtMom"],updeltaTgtMom)

            self.fill(h["UpFitCon"],upFitCon[hasTgtInt])
            self.fill(h["DnFitCon"],dnFitCon[hasTgtInt])
            self.fill(h["UpNHits"],upNhits[hasTgtInt])
            self.fill(h["DnNHits"],dnNhits[hasTgtInt])
            self.fill(h["UpNStraws"],upNstraws[hasTgtInt])
            self.fill(h["DnNStraws"],dnNstraws[hasTgtInt])
            self.fill(h["UpTQ"],upTQ[hasTgtInt])
            self.fill(h["DnTQ"],dnTQ[hasTgtInt])

            upmatupextraptgt = updnTgtMom - upupTgtMom
            upmatdnextraptgt = dndnTgtMom - dnupTgtMom
            upmatfittgt = dndnTgtMom - upupTgtMom
            self.fill(h["UpMatTgtUpExtrap"],upmatupextraptgt)
            self.fill(h["UpMatTgtDnExtrap"],upmatdnextraptgt)
            self.fill(h["UpMatTgtFit"],upmatfittgt)

            # no material
            goodNoMat = goodFinal & nomat
            updnNoMatMom = updnMom[goodNoMat]
            dndnNoMatMom = dndnMom[goodNoMat]
            upupNoMatMom = upupMom[goodNoMat]
            dnupNoMatMom = dnupMom[goodNoMat]
            self.fill(h["UpNoMatMom"],updnNoMatMom)
            self.fill(h["DnNoMatMom"],dndnNoMatMom)
            dndeltaNoMatMom = dndnNoMatMom - updnNoMatMom
            updeltaNoMatMom = dnupNoMatMom - upupNoMatMom
            self.fill(h["DnDeltaNoMatMom"],dndeltaNoMatMom)
            self.fill(h["UpDeltaNoMatMom"],updeltaNoMatMom)

            upmatupextrapnomat = updnNoMatMom - upupNoMatMom
            upmatdnextrapnomat = dndnNoMatMom - dnupNoMatMom
            upmatfitnomat = dndnNoMatMom - upupNoMatMom
            self.fill(h["UpMatNoMatUpExtrap"],upmatupextrapnomat)
            self.fill(h["UpMatNoMatDnExtrap"],upmatdnextrapnomat)
            self.fill(h["UpMatNoMatFit"],upmatfitnomat)

            # MC
            updnsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() > 0.0) & upGoodFit & goodFinal
            dndnsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() > 0.0) & dnGoodFit & goodFinal
            upupsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() < 0.0) & upGoodFit & goodFinal
            dnupsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() < 0.0) & dnGoodFit & goodFinal
            updnMomMC = upSegsMC[updnsegmc].mom.magnitude()
            dndnMomMC = dnSegsMC[dndnsegmc].mom.magnitude()
            upupMomMC = upSegsMC[upupsegmc].mom.magnitude()
            dnupMomMC = dnSegsMC[dnupsegmc].mom.magnitude()
            updnGoodMC = ak.count_nonzero(updnMomMC,axis=1,keepdims=True)==1
            dndnGoodMC = ak.count_nonzero(dndnMomMC,axis=1,keepdims=True)==1
            upupGoodMC = ak.count_nonzero(upupMomMC,axis=1,keepdims=True)==1
            dnupGoodMC = ak.count_nonzero(dnupMomMC,axis=1,keepdims=True)==1
            upGoodMC = updnGoodMC & upupGoodMC
            dnGoodMC = dndnGoodMC & dnupGoodMC
            upmatmc = updnMomMC[upGoodMC] - upupMomMC[upGoodMC]
            dnmatmc = dndnMomMC[dnGoodMC] - dnupMomMC[dnGoodMC]
            self.fill(h["UpMatMC"],upmatmc)

            upres = upupMom[upupGoodMC] - upupMomMC[upupGoodMC]
            dnres = dndnMom[dndnGoodMC] - dndnMomMC[dndnGoodMC]
            self.fill(h["UpMomRes"],upres)
            self.fill(h["DnMomRes"],dnres)
            # pull: resolution divided by the fit momentum error
            upupMomErr = upSegs[upupseg & goodFinal].momerr
            dndnMomErr = dnSegs[dndnseg & goodFinal].momerr
            uppull = upres/upupMomErr[upupGoodMC]
            dnpull = dnres/dndnMomErr[dndnGoodMC]
            self.fill(h["UpMomPull"],uppull)
            self.fill(h["DnMomPull"],dnpull)

            updnsegtgtmc = updnsegmc & hasTgtInt & upGoodMC
            dndnsegtgtmc = dndnsegmc & hasTgtInt & dnGoodMC
            upupsegtgtmc = upupsegmc & hasTgtInt & upGoodMC
            dnupsegtgtmc = dnupsegmc & hasTgtInt & dnGoodMC
            updnMomTgtMC = upSegsMC[updnsegtgtmc].mom.magnitude()
            dndnMomTgtMC = dnSegsMC[dndnsegtgtmc].mom.magnitude()
            upupMomTgtMC = upSegsMC[upupsegtgtmc].mom.magnitude()
            dnupMomTgtMC = dnSegsMC[dnupsegtgtmc].mom.magnitude()

            upmattgtmc = updnMomTgtMC - upupMomTgtMC
            dnmattgtmc = dndnMomTgtMC - dnupMomTgtMC
            self.fill(h["UpMatTgtMC"],upmattgtmc)

            updnsegnomatmc = updnsegmc & goodNoMat & upGoodMC
            dndnsegnomatmc = dndnsegmc & goodNoMat & dnGoodMC
            upupsegnomatmc = upupsegmc & goodNoMat & upGoodMC
            dnupsegnomatmc = dnupsegmc & goodNoMat & dnGoodMC
            updnMomNoMatMC = upSegsMC[updnsegnomatmc].mom.magnitude()
            dndnMomNoMatMC = dnSegsMC[dndnsegnomatmc].mom.magnitude()
            upupMomNoMatMC = upSegsMC[upupsegnomatmc].mom.magnitude()
            dnupMomNoMatMC = dnSegsMC[dnupsegnomatmc].mom.magnitude()

            upmatnomatmc = updnMomNoMatMC - upupMomNoMatMC
            dnmatnomatmc = dndnMomNoMatMC - dnupMomNoMatMC
            self.fill(h["UpMatNoMatMC"],upmatnomatmc)



        print("\nFrom", NEvent,"total events found", NGood, "with good reco,", NMatch,"matching reflections,", NFinal, "final selections and",h["UpTgtMom"].sum(), "with Target")

    def Write(self,savefile):
        with h5py.File(savefile, 'w') as hdf5file:
            hdf5file.attrs["HistReflectionsVersion"] = self.Version
            for h in self.H.values():
                HistUtil.save_hist(h,hdf5file)
        self.SaveFile = savefile

    def Read(self,savefile):
        # replace the histograms with those in savefile.  Histograms missing from the file
        # (made before they were added) are left empty, and skipped when plotting
        with h5py.File(savefile, 'r') as hdf5file:
            version = int(hdf5file.attrs.get("HistReflectionsVersion",1))
        self.Missing = set()
        for key,(name,label,*_) in self.Defs.items():
            try:
                self.H[key] = HistUtil.load_hist(name=name,label=label,file=savefile)
            except KeyError:
                self.H[key].reset()
                self.Missing.add(key)
        if self.Missing:
            print("Histograms not in",savefile,"(rerun HistReflections to make them):",", ".join(sorted(self.Missing)))
        # version 1 files have the DeltaTime labels swapped: swap the contents back
        if version < 2 and not {"UpDeltaTime","DnDeltaTime"} & self.Missing:
            up, dn = self.H["UpDeltaTime"].view(), self.H["DnDeltaTime"].view()
            up[:], dn[:] = dn.copy(), up.copy()
        self.SaveFile = savefile

    # plotting
    def plotPanels(self,panels,legloc="upper right",size=5):
        # make a figure with 1 panel (axis) for each list of histogram keys, overlaying those histograms
        fig, axs = plt.subplots(1,len(panels),layout='constrained',figsize=(size*len(panels),size))
        axs = np.atleast_1d(axs)
        for ax,keys in zip(axs,panels):
            present = [key for key in keys if key not in self.Missing]
            for key in present:
                HistUtil.plot(self.H[key],ax)
            if present:
                ax.legend(loc=legloc)
            else:
                ax.text(0.5,0.5,", ".join(keys)+"\nnot in file",transform=ax.transAxes,ha="center",va="center")
        return fig, axs

    def fitPanel(self,key,ax,fitobj,legloc="upper right"):
        # fit histogram 'key' and draw the result on ax
        h = self.H[key]
        if key in self.Missing or HistUtil.integral(h) <= 0:
            return None
        try:
            result = HistUtil.fit(h,fitobj,subplot=ax)
        except (RuntimeError,ValueError) as err:
            print(fitobj.name(),"fit of",key,"failed:",err)
            return None
        ax.legend(loc=legloc)
        return result

    def PlotQuality(self):
        self.plotPanels([[ud+var for ud in ["Up","Dn"]] for var in ["NHits","NStraws","FitCon","TQ"]])

    def PlotIntersections(self):
        self.plotPanels([["NIPA","NST"],["NIPATgt","NSTTgt"]])

    def PlotMomentum(self):
        self.plotPanels([[ud+sel+"Mom" for sel in ["","Tgt","NoMat"]] for ud in ["Up","Dn"]])

    def PlotDeltaMomentum(self):
        self.plotPanels([[ud+"Delta"+sel+"Mom" for sel in ["","Tgt","NoMat"]] for ud in ["Up","Dn"]])

    def PlotMomRes(self):
        # Crystal Ball fits; the upstream tail is on the opposite side
        fig, (up,dn) = self.plotPanels([["UpMomRes"],["DnMomRes"]])
        self.fitPanel("UpMomRes",up,FitFunctions.CrystalBall(reverse=True))
        self.fitPanel("DnMomRes",dn,FitFunctions.CrystalBall())

    def PlotMomPull(self):
        # momentum pull ((reco-MC)/fit error) at the comparison surface, with DSCB fits
        fig, axs = self.plotPanels([["UpMomPull"],["DnMomPull"]],legloc="upper left")
        for key,ax in zip(["UpMomPull","DnMomPull"],axs):
            self.fitPanel(key,ax,FitFunctions.DSCB(),legloc="upper left")

    def PlotUpstreamMat(self):
        self.plotPanels([["UpMat"+sel+comp for comp in ["UpExtrap","DnExtrap","Fit","MC"]] for sel in ["","Tgt","NoMat"]],legloc="upper left")

    def PlotTime(self):
        self.plotPanels([["UpDeltaTime","DnDeltaTime"]])

    def plotMethods(self):
        return [m for m in dir(self) if m.startswith("Plot") and m != "PlotAll" and callable(getattr(self,m))]

    def PlotAll(self):
        for method in self.plotMethods():
            getattr(self,method)()

    def SavePlots(self,rootdir,dirname=None):
        # save the output of all Plot* functions as .png files in rootdir/dirname.
        # dirname defaults to the name of the histogram file, without extension
        if dirname is None:
            if self.SaveFile is None:
                raise ValueError("SavePlots: no histogram file read or written; provide dirname")
            dirname = os.path.splitext(os.path.basename(self.SaveFile))[0]
        return HistUtil.save_plots(self,rootdir,dirname)
