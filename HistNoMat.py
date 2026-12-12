#
# make and plot histograms of reflecting particles that have no material (ST foil or IPA) intersections,
# split by particle charge (taken from the sign of the fit PDG code).
# Use HistNoMat(momrange,pdg,sid) + Loop + Write to make histograms, and
# HistNoMat.Load(savefile) + Plot* (or PlotAll, SavePlots) to plot them from a file.
# Opposite charge distributions are overlaid, with the second charge normalized to the area of the first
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

class HistNoMat(object):
    PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}

    def __init__(self,momrange,pdg,sid):
        # particle type: the absolute PDG code (11=electron, 13=muon).  Both charges are histogrammed
        self.PDG = abs(pdg)
        PDGNames = self.PDGNames
        # charge -> PDG code.  For leptons, a positive PDG code means negative charge
        self.Charges = [-1,1]
        self.ChargePDG = {-1:self.PDG, 1:-self.PDG}
        self.ChargeName = { q : PDGNames[self.ChargePDG[q]] for q in self.Charges }
        self.PDGName = PDGNames[self.PDG]
        # setup cuts
        self.MinNHits = 15
        self.MinFitCon = 1.0e-6
        self.MaxDeltaT = 5.0 # nsec
        self.MomRange = momrange
        self.MinTQ = 0.0
        # Surface Ids
        self.SID = sid
        self.CompName = SID.SurfaceName(sid)
        # file the histograms were last read from or written to
        self.SaveFile = None
        # keys of histograms missing (for any charge) from the last file read
        self.Missing = set()
        # histogram definitions: key -> (bins, range, xlabel, title).  '#P' in the title is replaced by
        # the particle name.  Histograms are saved as /key/<particle name>, which defines the hdf5 file format
        at = " at "+self.CompName
        nhitrange = [0.5,200.5]
        D = {}
        # fit quality
        for ud,udl in [("Up","Up"),("Dn","Down")]:
            D[ud+"TQ"] = (100,[0.0,1.0],"ANN Result",udl+" Track Quality")
            D[ud+"FitCon"] = (100,[0.0,1.0],"Fit Consistency",udl+" Fit Consistency")
            D[ud+"NHits"] = (100,nhitrange,"N Hits",udl+" Fit N Hits")
            D[ud+"NStraws"] = (100,nhitrange,"N Straws",udl+" Fit N Straws")
        for ud,udl in [("Dn","Downstream"),("Up","Upstream")]:
            D[ud+"Mom"] = (100,[40.0,250.0],"Fit Momentum (MeV)","#P "+udl+" Momentum"+at)
            D[ud+"DeltaMom"] = (150,[-10,5],"Downstream - Upstream Momentum (MeV)","#P "+udl+" $\\Delta$ Momentum"+at)
        # upstream material effect
        D["UpMatFit"] = (100,[-8,1],"Downstream Fit - Upstream Fit P @ TT_Front (MeV)","#P Upstream Material $\\Delta$ P @ TT_Front (NoMat)")
        for ud,udl in [("Up","Upstream"),("Dn","Downstream")]:
            D[ud+"MomRes"] = (150,[-3,3],"Reco-MC Momentum (MeV)","#P "+udl+" Track Momentum Resolution"+at)
            D[ud+"MomPull"] = (160,[-8,8],"(Reco-MC)/$\\sigma_{P}$","#P "+udl+" Track Momentum Pull"+at)
        for ud,udl in [("Dn","Downstream"),("Up","Upstream")]:
            D[ud+"DeltaTime"] = (100,[-8,8],"Downstream - Upstream time (ns)","#P "+udl+"-going $\\Delta$ Time"+at)
        self.Defs = D
        # histograms are stored in a dictionary keyed by charge, then by histogram key
        self.H = {}
        for q in self.Charges:
            pn = self.ChargeName[q]
            self.H[q] = { key : HistUtil.new_hist(name=key,label=pn,bins=b,range=r,xlabel=x,title=t.replace("#P",pn))
                          for key,(b,r,x,t) in D.items() }

    @classmethod
    def Load(cls,savefile,pdg=None,sid=None,momrange=None):
        # create from a file written by Write.  If pdg isn't given it's deduced from the particle names
        # in the file.  sid and momrange are only used for booking: titles and contents come from the file
        if pdg is None:
            pdg = cls.FilePDG(savefile)
        if sid is None:
            sid = SID.TT_Front()
        hn = cls(momrange,pdg,sid)
        hn.Read(savefile)
        return hn

    @classmethod
    def FilePDG(cls,savefile):
        # absolute PDG code of the particles saved in savefile
        with h5py.File(savefile, 'r') as hdf5file:
            labels = set(hdf5file["UpMom"].keys())
        for pdg in [11,13]:
            if labels == {cls.PDGNames[pdg],cls.PDGNames[-pdg]}:
                return pdg
        raise ValueError(f"Can't deduce particle type from {savefile} labels {labels}")

    def Print(self):
        print("HistNoMat, nhits =",self.MinNHits,"Mom Range",self.MomRange,"Comparison at",self.CompName,"Particles",[self.ChargeName[q] for q in self.Charges])

    @staticmethod
    def fill(h,vals):
        # flatten any jagged structure before filling
        h.fill(ak.to_numpy(ak.flatten(vals,axis=None)))

    def Loop(self,files,treename):
        # global counts
        NEvent = 0
        NGood = 0
        NMatch = 0
        NNoMat = 0
        NFinal = {q:0 for q in self.Charges}
        # append tree to files for uproot
        Files = [f+":"+treename for f in files]
        ibatch = 0
        print("Processing batch ",end=' ')
        for batch,rep in uproot.iterate(Files,filter_name="/evtinfo|trk.trk|trksegs|trksegsmc|trkqual/i",report=True):
            print(ibatch,end=' ')
            ibatch = ibatch+1
            segs = batch['trksegs'] # track fit samples
            nhits = batch['trk.nactive']  # track N hits
            nstraws = batch['trk.nmatactive']  # track N straws
            fitcon = batch['trk.fitcon']  # track fit consistency
            fitpdg = batch['trk.pdg']  # track fit particle PDG code
            trkQual = batch['trkqual.result']  # track fit quality
            # Separate by upstream, downstream track
            upSegs = segs[:,0]
            dnSegs = segs[:,1]
            upFitCon = fitcon[:,0]
            dnFitCon = fitcon[:,1]
            upNhits = nhits[:,0]
            dnNhits = nhits[:,1]
            upNstraws = nstraws[:,0]
            dnNstraws = nstraws[:,1]
            upTQ = trkQual[:,0]
            dnTQ = trkQual[:,1]
            upPDG = fitpdg[:,0]
            dnPDG = fitpdg[:,1]
            # MC
            trksegsmc = batch['trksegsmc']
            upSegsMC = trksegsmc[:,0]
            dnSegsMC = trksegsmc[:,1]
            assert((len(upSegs) == len(dnSegs)) & (len(upSegs) == len(upNhits)) & (len(upNhits) == len(dnNhits)) & (len(upTQ) == len(dnTQ)) & (len(upTQ) == len(upSegs)) & (len(upPDG) == len(upSegs)))
            NEvent += len(upSegs)

            # select based on fit quality
            upGoodFit = (upNhits >= self.MinNHits) & (upFitCon > self.MinFitCon) & (upTQ > self.MinTQ)
            dnGoodFit = (dnNhits >= self.MinNHits) & (dnFitCon > self.MinFitCon) & (dnTQ > self.MinTQ)
            NGood += ak.count_nonzero(upGoodFit & dnGoodFit)
            # select the segments of interest and require consistency
            updnseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() > 0.0) & upGoodFit
            dndnseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() > 0.0) & dnGoodFit
            upupseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() < 0.0) & upGoodFit
            dnupseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() < 0.0) & dnGoodFit
            updncnt = ak.sum(updnseg,axis=1)
            upupcnt = ak.sum(upupseg,axis=1)
            dnupcnt = ak.sum(dnupseg,axis=1)
            dndncnt = ak.sum(dndnseg,axis=1)
            goodMatch = (updncnt == dndncnt) & (updncnt == 1) & (upupcnt == dnupcnt) & (upupcnt == 1)
            NMatch += ak.count_nonzero(goodMatch)
            # no material requirement: no IPA or target foil intersections in either fit
            nfoil = ak.count_nonzero(upSegs.sid==SID.ST_Foils(),axis=1) + ak.count_nonzero(dnSegs.sid==SID.ST_Foils(),axis=1)
            nipa = ak.count_nonzero(upSegs.sid==SID.IPA(),axis=1) + ak.count_nonzero(dnSegs.sid==SID.IPA(),axis=1)
            nomat = (nipa==0) & (nfoil==0)
            NNoMat += ak.count_nonzero(goodMatch & nomat)
            # time difference
            dnDeltaTimeAll = dnSegs[dndnseg & goodMatch].time - upSegs[updnseg & goodMatch].time
            upDeltaTimeAll = dnSegs[dnupseg & goodMatch].time - upSegs[upupseg & goodMatch].time
            goodDeltaT = ak.all(abs(dnDeltaTimeAll) < self.MaxDeltaT,axis=1) & ak.all(abs(upDeltaTimeAll) < self.MaxDeltaT,axis=1)
            goodFinal = goodMatch & goodDeltaT & nomat

            # MC segment selection (charge-independent part)
            updnsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() > 0.0) & upGoodFit
            dndnsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() > 0.0) & dnGoodFit
            upupsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() < 0.0) & upGoodFit
            dnupsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() < 0.0) & dnGoodFit

            # split by charge: both fits must have the PDG code of this charge
            for q in self.Charges:
                h = self.H[q]
                qpdg = self.ChargePDG[q]
                isq = (upPDG == qpdg) & (dnPDG == qpdg)
                # time differences (before the time cut)
                tsel = goodMatch & nomat & isq
                self.fill(h["DnDeltaTime"],dnDeltaTimeAll[tsel])
                self.fill(h["UpDeltaTime"],upDeltaTimeAll[tsel])
                sel = goodFinal & isq
                NFinal[q] += ak.count_nonzero(sel)
                # fit quality
                self.fill(h["UpFitCon"],upFitCon[sel])
                self.fill(h["DnFitCon"],dnFitCon[sel])
                self.fill(h["UpNHits"],upNhits[sel])
                self.fill(h["DnNHits"],dnNhits[sel])
                self.fill(h["UpNStraws"],upNstraws[sel])
                self.fill(h["DnNStraws"],dnNstraws[sel])
                self.fill(h["UpTQ"],upTQ[sel])
                self.fill(h["DnTQ"],dnTQ[sel])
                # momentum
                updnMom = upSegs[updnseg & sel].mom.magnitude()
                dndnMom = dnSegs[dndnseg & sel].mom.magnitude()
                upupMom = upSegs[upupseg & sel].mom.magnitude()
                dnupMom = dnSegs[dnupseg & sel].mom.magnitude()
                self.fill(h["UpMom"],updnMom)
                self.fill(h["DnMom"],dndnMom)
                # make sure to cut symmetrically on momentum
                dnSumMom = dndnMom + updnMom # downstream-going crossing, both fits
                upSumMom = dnupMom + upupMom # upstream-going crossing, both fits
                goodDnMom = (dnSumMom > 2*self.MomRange[0]) & (dnSumMom < 2*self.MomRange[1])
                goodUpMom = (upSumMom > 2*self.MomRange[0]) & (upSumMom < 2*self.MomRange[1])
                self.fill(h["DnDeltaMom"],dndnMom[goodDnMom] - updnMom[goodDnMom])
                self.fill(h["UpDeltaMom"],dnupMom[goodUpMom] - upupMom[goodUpMom])
                # upstream material effect
                self.fill(h["UpMatFit"],dndnMom - upupMom)
                # MC truth
                updnMomMC = upSegsMC[updnsegmc & sel].mom.magnitude()
                dndnMomMC = dnSegsMC[dndnsegmc & sel].mom.magnitude()
                upupMomMC = upSegsMC[upupsegmc & sel].mom.magnitude()
                dnupMomMC = dnSegsMC[dnupsegmc & sel].mom.magnitude()
                updnGoodMC = ak.num(updnMomMC,axis=1)==1
                dndnGoodMC = ak.num(dndnMomMC,axis=1)==1
                upupGoodMC = ak.num(upupMomMC,axis=1)==1
                upGoodMC = updnGoodMC & upupGoodMC
                # resolution
                self.fill(h["UpMomRes"],upupMom[upupGoodMC] - upupMomMC[upupGoodMC])
                self.fill(h["DnMomRes"],dndnMom[dndnGoodMC] - dndnMomMC[dndnGoodMC])
                # pull: resolution divided by the fit momentum error
                upupMomErr = upSegs[upupseg & sel].momerr
                dndnMomErr = dnSegs[dndnseg & sel].momerr
                self.fill(h["UpMomPull"],(upupMom[upupGoodMC] - upupMomMC[upupGoodMC])/upupMomErr[upupGoodMC])
                self.fill(h["DnMomPull"],(dndnMom[dndnGoodMC] - dndnMomMC[dndnGoodMC])/dndnMomErr[dndnGoodMC])

        print("\nFrom", NEvent,"total events found", NGood, "with good reco,", NMatch,"matching reflections,", NNoMat, "with no material, and final selections",
              ", ".join(f"{NFinal[q]} {self.ChargeName[q]}" for q in self.Charges))

    def Write(self,savefile):
        with h5py.File(savefile, 'w') as hdf5file:
            for q in self.Charges:
                for h in self.H[q].values():
                    HistUtil.save_hist(h,hdf5file)
        self.SaveFile = savefile

    def Read(self,savefile):
        # replace the histograms with those in savefile.  Histograms missing from the file
        # (made before they were added) are left empty, and skipped when plotting
        self.Missing = set()
        for q in self.Charges:
            for key in self.Defs:
                try:
                    self.H[q][key] = HistUtil.load_hist(name=key,label=self.ChargeName[q],file=savefile)
                except KeyError:
                    self.H[q][key].reset()
                    self.Missing.add(key)
        if self.Missing:
            print("Histograms not in",savefile,"(rerun HistNoMat to make them):",", ".join(sorted(self.Missing)))
        self.SaveFile = savefile

    # plotting
    def Overlay(self,key,axis,legloc="upper right"):
        # overlay the 2 charges for histogram 'key'.  The first charge is drawn as-is, the others are scaled to its area.
        # Returns {charge: (line color, scale factor)}
        if key in self.Missing:
            axis.text(0.5,0.5,key+"\nnot in file",transform=axis.transAxes,ha="center",va="center")
            return {}
        ref = self.H[self.Charges[0]][key]
        refint = HistUtil.integral(ref)
        drawn = {}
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
        for q in drawn:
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

    def overlayPanels(self,keys,legloc="upper right",fit=False,size=5):
        # make a figure with 1 panel per key, overlaying the charges, optionally with DSCB fits
        fig, axs = plt.subplots(1,len(keys),layout='constrained',figsize=(size*len(keys),size))
        axs = np.atleast_1d(axs)
        for key,ax in zip(keys,axs):
            drawn = self.Overlay(key,ax,legloc=legloc)
            if fit:
                self.FitDSCB(key,ax,drawn)
        return fig, axs

    def PlotQuality(self):
        fig, axs = plt.subplots(2,4,layout='constrained', figsize=(20,10))
        for irow,ud in enumerate(["Up","Dn"]):
            self.Overlay(ud+"NHits",axs[irow,0])
            self.Overlay(ud+"NStraws",axs[irow,1])
            self.Overlay(ud+"FitCon",axs[irow,2])
            self.Overlay(ud+"TQ",axs[irow,3],legloc="upper left")

    def PlotMomentum(self):
        self.overlayPanels(["UpMom","DnMom"])

    def PlotDeltaMomentum(self):
        self.overlayPanels(["UpDeltaMom","DnDeltaMom"],legloc="upper left",fit=True)

    def PlotMomRes(self):
        self.overlayPanels(["UpMomRes","DnMomRes"])

    def PlotMomPull(self):
        # momentum pull ((reco-MC)/fit error) at the comparison surface, with DSCB fits for each charge
        self.overlayPanels(["UpMomPull","DnMomPull"],legloc="upper left",fit=True)

    def PlotUpstreamMat(self):
        self.overlayPanels(["UpMatFit"],legloc="upper left")

    def PlotTime(self):
        self.overlayPanels(["UpDeltaTime","DnDeltaTime"])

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
