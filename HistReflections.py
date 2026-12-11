#
# make histograms of reflecting particles
#
import uproot
import awkward as ak
import behaviors
from matplotlib import pyplot as plt
import uproot
import numpy as np
import math
from scipy import special
import SurfaceIds as SID
import h5py
import HistUtil

class HistReflections(object):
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
        # histograms are stored in a dictionary keyed by histogram name.
        # The saved name/label (used by PlotReflections) is set separately in new_hist
        self.H = {}
        h = self.H
        # fit quality histograms
        h["UpTQ"] = HistUtil.new_hist(name="HUpTQ",bins=100,range=[0.0,1.0],label="Up TrkQual",title=self.PDGName+" Track Quality",xlabel="ANN Result")
        h["DnTQ"] = HistUtil.new_hist(name="HDnTQ",bins=100,range=[0.0,1.0],label="Down TrkQual",title=self.PDGName+" Track Quality",xlabel="ANN Result")
        h["UpFitCon"] = HistUtil.new_hist(name="HUpFitCon",bins=100,range=[0.0,1.0],label="Up FitCon",title=self.PDGName+" Fit Consistency",xlabel="Fit Consistency")
        h["DnFitCon"] = HistUtil.new_hist(name="HDnFitCon",bins=100,range=[0.0,1.0],label="Down FitCon",title=self.PDGName+" Fit Consistency",xlabel="Fit Consistency")
        # counts
        h["UpNHits"] = HistUtil.new_hist(name="HUpNHits",bins=100,range=[0.5,100.5],label="Up NActive",title=self.PDGName+" Fit N Hits",xlabel="N Hits")
        h["DnNHits"] = HistUtil.new_hist(name="HDnNHits",bins=100,range=[0.5,100.5],label="Down NActive",title=self.PDGName+" Fit N Hits",xlabel="N Hits")
        h["UpNStraws"] = HistUtil.new_hist(name="HUpNStraws",bins=100,range=[0.5,100.5],label="Up NStraws",title=self.PDGName+" Fit N Straws",xlabel="N Straws")
        h["DnNStraws"] = HistUtil.new_hist(name="HDnNStraws",bins=100,range=[0.5,100.5],label="Down NStraws",title=self.PDGName+" Fit N Straws",xlabel="N Straws")

        # intersection histograms
        nNMatBins = 31
        NMatRange = [-0.5,30.5]
        h["NST"] = HistUtil.new_hist(bins=nNMatBins,range=NMatRange,name="NInter",label="All ST",xlabel="N Intersections",title=self.PDGName+" Material Intersections")
        h["NIPA"] = HistUtil.new_hist(bins=nNMatBins,range=NMatRange,name="NInter",label="All IPA",xlabel="N Intersections",title=self.PDGName+" Material Intersections")
        h["NSTTgt"] = HistUtil.new_hist(bins=nNMatBins,range=NMatRange,name="NInter",label="Target ST",xlabel="N Intersections",title=self.PDGName+" Material Intersections")
        h["NIPATgt"] = HistUtil.new_hist(bins=nNMatBins,range=NMatRange,name="NInter",label="Target IPA",xlabel="N Intersections",title=self.PDGName+" Material Intersections")
        # Momentum histograms
        nMomBins = 100
        momrange=(40.0,220.0)
        nDeltaMomBins = 150
        deltaMomRange=(-10,5)
        nDeltaMomBins = 150
        nMomResBins = 150
        momResRange=(-3,3)
        nMomPullBins = 160
        momPullRange=(-8,8)
        nDeltaTimeBins = 100
        deltaTimeRange = [-8,8]
        nUpMatBins = 100
        upMatRange = [-8,1]
        h["DnMom"] = HistUtil.new_hist(name="DnMom",label="All", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)", title=self.PDGName+" Downstream Momentum at "+self.CompName)
        h["DnTgtMom"] = HistUtil.new_hist(name="DnMom",label="$N_{ST}$>0", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)", title=self.PDGName+" Downstream Momentum at "+self.CompName)
        h["DnNoMatMom"] = HistUtil.new_hist(name="DnMom",label="No Material", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)", title=self.PDGName+" Downstream Momentum at "+self.CompName)
        h["UpMom"] = HistUtil.new_hist(name="UpMom",label="All", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)",title=self.PDGName+" Upstream Momentum at "+self.CompName)
        h["UpTgtMom"] = HistUtil.new_hist(name="UpMom",label="$N_{ST}$>0", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)",title=self.PDGName+" Upstream Momentum at "+self.CompName)
        h["UpNoMatMom"] = HistUtil.new_hist(name="UpMom",label="No Material", bins=nMomBins, range=momrange, xlabel="Fit Momentum (MeV)",title=self.PDGName+" Upstream Momentum at "+self.CompName)

        # Momentum difference histograms, at upstream and downstream directions
        h["DnDeltaMom"] = HistUtil.new_hist(name="DnDeltaMom",label="All", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Downstream $\\Delta$ Momentum at "+self.CompName)
        h["DnDeltaTgtMom"] = HistUtil.new_hist(name="DnDeltaMom",label="$N_{ST}$>0", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Downstream $\\Delta$ Momentum at "+self.CompName)
        h["DnDeltaNoMatMom"] = HistUtil.new_hist(name="DnDeltaMom",label="No Material", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Downstream $\\Delta$ Momentum at "+self.CompName)

        h["UpDeltaMom"] = HistUtil.new_hist(name="UpDeltaMom",label="All", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Upstream $\\Delta$ Momentum at "+self.CompName)
        h["UpDeltaTgtMom"] = HistUtil.new_hist(name="UpDeltaMom",label="$N_{ST}$>0", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Upstream $\\Delta$ Momentum at "+self.CompName)
        h["UpDeltaNoMatMom"] = HistUtil.new_hist(name="UpDeltaMom",label="No Material", bins=nDeltaMomBins, range=deltaMomRange, xlabel="Downstream - Upstream Momentum (MeV)",title=self.PDGName+" Upstream $\\Delta$ Momentum at "+self.CompName)

        # Upstream material effect: compare fit and extrapolation (upstream and downstream fits)
        h["UpMatUpExtrap"] = HistUtil.new_hist(name="UpMatUpExtrap",label="UpExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (All)")
        h["UpMatTgtUpExtrap"] = HistUtil.new_hist(name="UpMatTgtUpExtrap",label="UpExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (Target)")
        h["UpMatNoMatUpExtrap"] = HistUtil.new_hist(name="UpMatNoMatUpExtrap",label="UpExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (No Material)")
        h["UpMatDnExtrap"] = HistUtil.new_hist(name="UpMatDnExtrap",label="DnExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (All)")
        h["UpMatTgtDnExtrap"] = HistUtil.new_hist(name="UpMatTgtDnExtrap",label="DnExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (Target)")
        h["UpMatNoMatDnExtrap"] = HistUtil.new_hist(name="UpMatNoMatDnExtrap",label="DnExtrap",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (No Material)")
        h["UpMatFit"] = HistUtil.new_hist(name="UpMatFit",label="Fit",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (All)")
        h["UpMatTgtFit"] = HistUtil.new_hist(name="UpMatTgtFit",label="Fit",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (Target)")
        h["UpMatNoMatFit"] = HistUtil.new_hist(name="UpMatNoMatFit",label="Fit",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (No Material)")
        # MC
        h["UpMatMC"] = HistUtil.new_hist(name="UpMatMC",label="MC",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (All)")
        h["UpMatTgtMC"] = HistUtil.new_hist(name="UpMatTgtMC",label="MC",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (Target)")
        h["UpMatNoMatMC"] = HistUtil.new_hist(name="UpMatNoMatMC",label="MC",bins=nUpMatBins, range=upMatRange, xlabel="$\\Delta$ Momentum (MeV)",title=self.PDGName+" Upstream Material $\\Delta$ P at "+self.CompName+" (No Material)")
        # Resolution
        h["UpMomRes"] = HistUtil.new_hist(name="UpMomRes",label="All",bins=nMomResBins, range=momResRange, xlabel="Reco-MC Momentum (MeV)",title=self.PDGName+" Upstream Momentum Resolution at "+self.CompName)
        h["DnMomRes"] = HistUtil.new_hist(name="DnMomRes",label="All",bins=nMomResBins, range=momResRange, xlabel="Reco-MC Momentum (MeV)",title=self.PDGName+" Downstream Momentum Resolution at "+self.CompName)
        # Pull
        h["UpMomPull"] = HistUtil.new_hist(name="UpMomPull",label="All",bins=nMomPullBins, range=momPullRange, xlabel="(Reco-MC)/$\\sigma_{P}$",title=self.PDGName+" Upstream Momentum Pull at "+self.CompName)
        h["DnMomPull"] = HistUtil.new_hist(name="DnMomPull",label="All",bins=nMomPullBins, range=momPullRange, xlabel="(Reco-MC)/$\\sigma_{P}$",title=self.PDGName+" Downstream Momentum Pull at "+self.CompName)

        # Time differences
        h["DnDeltaTime"] = HistUtil.new_hist(name="DeltaTime",label="Upstream",bins=nDeltaTimeBins, range=deltaTimeRange, xlabel="Downstream - Upstream time (ns)",title=self.PDGName+" $\\Delta$ Time at "+self.CompName)
        h["UpDeltaTime"] = HistUtil.new_hist(name="DeltaTime",label="Downstream",bins=nDeltaTimeBins, range=deltaTimeRange, xlabel="Downstream - Upstream time (ns)",title=self.PDGName+" $\\Delta$ Time at "+self.CompName)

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
            for h in self.H.values():
                HistUtil.save_hist(h,hdf5file)
