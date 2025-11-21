import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from matplotlib import gridspec
import matplotlib.path as mpath
from scipy.optimize import minimize
import h5py

class rupture:
    def __init__(self,N=4096,N2=1):
        """
        initialize
        :param         N: number of points in first direction
        :param        N2: number of points in second direction
        """

        self.N=N
        self.N2=N2

        # and initialize some parameters for rupture

        # smoothing length
        self.smlen=2.

        # should there be a specified max stress
        self.taumax=None

        # should there be a specified mean stress
        self.meanstress=None

        # shift the stress field so the max is at a particular location
        self.maxatzero=None

        # initialize with zero start attempts
        self.n_start_attempts=0

        # for calculating stress due to slip
        self.shmod,self.pr=3e10,0.25
        self.stif,self.k1,self.k2=\
            getstiffness(self.N2,self.N,dx1=1,dx2=1,shmod=self.shmod,pr=self.pr)
        
        if self.N2==1:
            # the rupture type for K calculations
            # 'straight' for 1-D
            self.ctype='straight'
            self.calc_k_now=self.calc_k_now_1D
            # how to update the tip locations
            self.update_tip=self.update_rupture_tip_1D_threshold
            # for plotting K
            self.plot_k_wloc=self.plot_k_wloc_1D
            # how to propagate
            self.propdir='right'
            # how to calculate stress due to slip
            self.slip2stress=taudot_FD_1d
            self.stress2slip=slipdot_FD_1d
            # how to find interior points
            self.find_inside=self.find_inside_1D
        else:
            # rupture type for K calculations
            # here do calculation at each azimuth, but always assume a circle
            self.ctype='approxcircle'
            self.calc_k_now=self.calc_k_now_2D_circle
            # how to update the tip locations
            self.update_tip=self.update_rupture_tip_radial_threshold
            self.update_tip=self.update_rupture_tip_mean_threshold
            # for plotting K
            self.plot_k_wloc=self.plot_k_wloc_general
            # how to calculate stress due to slip
            self.slip2stress=taudot_FD_2d
            self.stress2slip=slipdot_FD_2d
            # how to find interior points
            self.find_inside=self.find_inside_byrad_2D

        # specify starting locations
        self.xstart=0.
        self.xmin=5.
        self.ystart=0.
        self.ymin=self.xmin

        if self.N2>1:
            # choose a maximum tip spacing in grid points
            self.tipspc=3.
        # initialize the tip locations
        self.initial_tips()

        # how far to step in each tip update
        self.xstep=1.

        # minimum K for propagation
        self.Kmin=0.

        # stress field properties
        self.pdec=0.
        self.powref=1.
        self.lenref=10.

            
    def generate_random_stress(self,pdec=None,powref=None,lenref=None):
        """
        :param           N: length of the series
        :param        pdec: power-law decay variance ~ (len/lenref)^-pdec
        :param      powref: power at a reference length
        :param      lenref: the reference length, in grid points
        :param      taumax: specify the maximum stress 
        :param       smlen: a length scale to start smoothing
        :param   maxatzero: shift maximum stress to this position
        :return       strs: the stress profile
        :return          x: a list of locations for a distance grid
        """

        # set values
        if pdec is not None:
            self.pdec=pdec
        if powref is not None:
            self.powref=powref
        if lenref is not None:
            self.lenref=lenref

        # generate the stress field
        self.strs,self.x,self.y=\
            generate_stress(N=self.N,N2=self.N2,pdec=self.pdec,powref=self.powref,
                            lenref=self.lenref,taumax=self.taumax,smlen=self.smlen,
                            maxatzero=self.maxatzero,meanstress=self.meanstress)

        # maximum sizes
        self.rmax=np.minimum(-np.min(self.x),np.max(self.x))
        if self.N2>1:
            self.rmax=np.min([self.rmax,-np.min(self.y),np.max(self.y)])

        # also go ahead and compute distances from the centre and the azimuth
        x,y=np.meshgrid(self.x,self.y)
        self.r=x+1j*y
        self.az=np.angle(self.r) % (2*np.pi)
        self.r=np.abs(self.r)
        
        # note that no slip distribution has been calculated yet
        self.slip=None

        
    def smooth_starting_stress(self):
        """
        smooth the starting stress, setting everything 
        between self.xstart and self.xmin to the mean in that range
        """

        if self.N2==1:
            ii=np.logical_and(self.x>=self.xstart-self.xmin/2., self.x<=self.xmin/2.)
            self.strs[ii]=np.mean(self.strs[ii])
        else:
            xx,yy=np.meshgrid((self.x-self.xstart)/self.xmin,(self.y-self.ystart)/self.ymin)
            iok=np.power(xx,2)+np.power(yy,2)<=1
            self.strs[iok]=np.mean(self.strs[iok])

    def comp_stress(self,slip=None):
        """
        compute the stress for the current value of slip
        :param          slip: slip distribution, if given
        """

        # default is first slip
        if slip is None:
            slip=self.slip

        # compute predicted stress
        self.pstrs=self.slip2stress(slip,self.stif)

    def comp_slip(self,strs=None):
        """
        compute the stress for the current value of slip
        :param          strs: stress distribution, if given
        """

        # default is first slip
        if strs is None:
            strs=self.strs

        # compute predicted stress
        self.slip=self.stress2slip(strs,self.stif)

    def find_matching_slip(self,approach='iterative'):
        """
        find a slip distribution that matches the stress and has zero slip outside
        :param      approach: how to find the slip ('iterative' or 'search')
        """

        # find which values are inside
        iin=self.find_inside()
            
        if self.slip is None:
            # need a first guess, compute from stress
            self.comp_slip()

            # shift the mean slip outside the rupture area
            self.slip=self.slip-np.median(self.slip[~iin])

            # and set outside values to zero
            self.slip[~iin]=0.

        if 'iterative' in approach:
            # compute stress from that slip
            self.comp_stress()
            
            # initial mismatch
            msft=self.slip_strs_misfit(iin=iin)
            #print('Initial misfit {:0.3f}'.format(msft))


            ctr=0
            while ctr < 500 and msft>1e-4:
                ctr=ctr+1

                # set the interior stresses to closer to what we want
                self.pstrs[iin]=self.pstrs[iin]*0.5+self.strs[iin]*0.5

                # recompute slip
                self.comp_slip(strs=self.pstrs)
                
                msft=self.slip_strs_misfit(iin=iin)
                #print('Matching stress {:0.3f}'.format(msft))

                # shift the mean slip outside the rupture area
                self.slip=self.slip-np.median(self.slip[~iin])
                
                # set outside slip to smaller values
                self.slip[~iin]=self.slip[~iin]*0.5

                # recompute stress
                self.comp_stress()

                msft=self.slip_strs_misfit(iin=iin)
                #print('Matching slip {:0.3e}'.format(msft))



        if 'search' in approach:
            #print('now searching')

            self.slip[~iin]=0.
            res=minimize(fun=self.strs_misfit,x0=self.slip[iin],args=(iin))
                
        msft=self.strs_misfit(slipi=self.slip[iin],iin=iin)
        #print('Matching slip recomputed {:0.3f}'.format(msft))

        # save the final stress
        self.fstrs=self.strs-self.pstrs

    def slip_strs_misfit(self,iin):
        """
        calculate the misfit: do the stress and slip match those required?
        :param       iin: indices of the central points
        """

        if np.sum(iin):
            # want central stress to match the desired
            dfstrs=np.max(np.abs(self.strs[iin]-self.pstrs[iin]))
            
            # normalize by power
            self.dfstrs=dfstrs/np.max(np.abs(self.pstrs[iin]))
        else:
            # if there are no points to match, it matches
            self.dfstrs=0.


        if np.sum(~iin):
            # want outside slip to be zero
            dfslip=np.max(np.abs(self.slip[~iin]))
        else:
            # if there are no outside areas, they all match
            dfslip=0.

        # normalize by interior slip
        if np.sum(iin):
            self.dfslip=dfslip/np.max(np.abs(self.slip[iin]))
        else:
            # if there are no points to match, it matches
            self.dfslip=0.

        # total misfit
        msft=self.dfstrs+self.dfslip

        return msft


    def strs_misfit(self,slipi,iin):
        """
        calculate the misfit: does the stress match that required?
        :param     slipi: slip at interior points
        :param       iin: indices of the central points
        """

        # set interior slip
        self.slip[iin]=slipi

        # compute stress
        self.comp_stress()

        # want central stress to match the desired
        dfstrs=np.max(np.abs(self.strs[iin]-self.pstrs[iin]))

        # normalize by power
        self.dfstrs=dfstrs/np.max(np.abs(self.pstrs[iin]))

        # total misfit
        msft=self.dfstrs

        #print(msft)

        return msft

        
    def initial_tips(self):
        """
        pick some initial tip locations
        """

        if self.N2==1:
            # left and right
            ltip=np.round(self.xstart-self.xmin/2)-0.5
            rtip=np.round(ltip+self.xmin+0.5)-0.5
            self.rtips=np.array([ltip,rtip])
        else:
            # radial points
            self.Nt=int(np.ceil(self.xmin*2*np.pi/self.tipspc))
            self.rtips=np.ones(self.Nt,dtype=float)*self.xmin
            self.atips=np.linspace(0,2*np.pi,self.Nt+1)[0:-1]


        # number of tips
        self.Nt=self.rtips.size

    def divide_tips(self):
        """
        divide tips if needed
        """

        # number of points needed now
        Nti=int(np.ceil(np.max(self.rtips)*2*np.pi/self.tipspc))

        # only update if needed
        if Nti>self.Nt:
            # split into two and average to get intermediate values
            rtips=np.append(self.rtips,self.rtips[0])
            atips=np.append(self.atips,self.atips[0]+2*np.pi)
            rtips=(rtips[0:-1]+rtips[1:])/2.
            atips=(atips[0:-1]+atips[1:])/2.
            Ksave=np.append(self.Ksave,self.Ksave[:,0:1],axis=1)
            Rsave=np.append(self.Rsave,self.Rsave[:,0:1],axis=1)
            Ksave=(Ksave[:,0:-1]+Ksave[:,1:])/2.
            Rsave=(Rsave[:,0:-1]+Rsave[:,1:])/2.
            
            # add the new values
            self.atips=np.append(self.atips,atips) % (2*np.pi)
            self.rtips=np.append(self.rtips,rtips)
            self.Ksave=np.append(self.Ksave,Ksave,axis=1)
            self.Rsave=np.append(self.Rsave,Rsave,axis=1)

            # and sort
            ix=np.argsort(self.atips)
            self.atips=self.atips[ix]
            self.rtips=self.rtips[ix]
            self.Ksave=self.Ksave[:,ix]
            self.Rsave=self.Rsave[:,ix]

            # number of tips
            self.Nt=self.rtips.size
            

    def find_inside_1D(self,rtips=None,atips=None):
        """
        :param   rtips:   alternative tips, if known
        :param   atips:   tip azimuths, not used
        :return     ii:   indices of the points inside, from one tip to the other
        """

        # default endpoints
        if rtips is None:
            rtips=self.rtips

        # in range
        ii=np.logical_and(self.x>=rtips[0],self.x<=rtips[1])

        return ii

    def find_inside_byrad_2D(self,rtips=None,atips=None):
        """
        :param   rtips:   alternative tips, if known
        :param   atips:   tip azimuths, if known
        :return     ii:   indices of the points inside: within the specified radii
        """

    
        # default endpoints
        if rtips is None:
            rtips=self.rtips
        if atips is None:
            atips=self.atips

        # relative radii
        rdh=np.interp(self.az,np.append(atips,atips[0]+2*np.pi),
                      np.append(rtips,rtips[0]))

        # inside the radius?
        ii=self.r<rdh

        return ii
            
        
    def generate_starting_stress(self,max_attempts=30):
        """
        generate a starting stress such that a rupture will continue
        
        :param      max_attempts: maximum number of attempats to generate a starting stress that
                                   has an event that ruptures out from the centre
        """

        kok=False
        ctr=0

        while not kok and ctr<max_attempts:
            ctr=ctr+1
            
            # generate a random stress field
            self.generate_random_stress()

            # smooth near the starting location
            self.smooth_starting_stress()

            # calculate the initial K values
            self.initial_tips()
            rtips=self.rtips.copy()
            self.calc_k_now()

            # get a draft initialization of the K values through time
            self.Ksave=self.Know.copy().reshape([1,self.Know.size])
            self.Rsave=self.rtips.copy().reshape([1,self.rtips.size])
            self.moved=True
            
            # update the tip locations: starting stress sensible if we've moved
            self.update_tip()
            kok=self.moved

        # record the number of starting attempts
        self.n_start_attempts=int(ctr)

        # recalculate
        self.rtips=rtips
        self.calc_k_now()
            
        # initialize the K values through time
        self.Ksave=self.Know.copy().reshape([1,self.Know.size])
        self.Rsave=self.rtips.copy().reshape([1,self.rtips.size])
        self.moved=True

    def simulate_rupture(self):
        """
        assume we've created a sensible starting stress, and 
        continue a rupture until there's no more propagation
        """

        while self.moved:
            # recompute K and moved tips if necessary
            self.update_tip()
            
            # add more resolution of the tips if needed
            if self.N2>1:
                self.divide_tips()
            
    #####----------------FOR K CALCULATIONS-------------------------########


    def calc_k_now_2D_circle(self,rtips=None,atips=None):
        """
        calculate K at the current rupture tips, 
        assuming points are within a circle
        :param       rtips: rupture tip location, distance from centre
        :param       atips: azimuths of rupture tips, in radians
        current Ks saved as self.Knows
        """

        # default endpoints
        if rtips is None:
            rtips=self.rtips
        if atips is None:
            atips=self.atips

        # relative radii
        rdh=np.interp(self.az,np.append(atips,atips[0]+2*np.pi),
                      np.append(rtips,rtips[0]))

        # inside the radius?
        jok=self.find_inside()
        Nsum=np.sum(jok)
        self.inside=jok

        # collect the radii and azimuths to sum
        strs=self.strs[jok].reshape([1,Nsum])
        az=self.az[jok].reshape([Nsum,1])
        r=np.divide(self.r[jok],rdh[jok]).reshape([Nsum,1])

        # collect the tips for comparison
        azt=atips.reshape([1,self.Nt])
        rt=rtips.reshape([1,self.Nt])

        # multiply factor for each point
        wgts=np.power(1-np.power(r,2),0.5)
        dm=np.multiply(r,np.cos(az-azt))
        dm=1+np.power(r,2)+dm
        wgts=np.divide(wgts,dm)

        # multiply by stress and sum
        K=np.dot(self.strs[jok],wgts)

        # and finally scale
        self.Know=np.divide(K,np.pi**(1.5)*np.power(self.rtips,0.5))
    
    def calc_k_now_1D(self,rtips=None):
        """
        calculate K at the current rupture tips
        :param       rtips: rupture tip location
        current Ks saved as self.Knows
        """

        # default endpoints
        if rtips is None:
            rtips=self.rtips

        # points of interest
        ii=self.find_inside(rtips=rtips)

        # length
        c=np.diff(rtips)[0]

        # equations from Lawn, 1993
        # weights for RH tip
        wgts=np.power(c**2-np.power(self.x[ii]-rtips[0],2),-0.5)
        Kr=np.dot(wgts,self.strs[ii])*(c**(-0.5))*(2/np.pi**0.5)

        # weights for LH tip
        wgts=np.power(c**2-np.power(rtips[1]-self.x[ii],2),-0.5)
        Kl=np.dot(wgts,self.strs[ii])*(c**(-0.5))*(2/np.pi**0.5)

        # save current values
        self.Know=np.array([Kl,Kr])

    def update_rupture_tip_1D_threshold(self):
        """
        update the rupture tip location
        step forward one grid point if K>Kmin, 
        don't step if not
        """

        # remember if we've moved
        self.moved=False

        # move to the right?
        if self.propdir in ['right','both']:
            if self.Know[1]>self.Kmin and self.rtips[1]<self.x[-1]:
                self.rtips[1]=self.rtips[1]+self.xstep
                self.moved=True

        # move to the left?
        if self.propdir in ['left','both']:
            if self.Know[0]>self.Kmin and self.rtips[0]>self.x[0]:
                self.rtips[0]=self.rtips[0]-self.xstep
                self.moved=True

        # recompute K
        if self.moved:
            self.calc_k_now()

            # save the new values
            self.Rsave=np.append(self.Rsave,self.rtips.reshape([1,self.rtips.size]),axis=0)
            self.Ksave=np.append(self.Ksave,self.Know.reshape([1,self.Know.size]),axis=0)

    def update_rupture_tip_radial_threshold(self):
        """
        update the rupture tip location
        step forward one grid point if K>Kmin, 
        don't step if not
        """

        # remember if we've moved
        self.moved=False

        # decide whether to move each location
        for kt in range(0,self.Nt):
            if self.Know[kt]>self.Kmin:
                self.rtips[kt]=self.rtips[kt]+self.xstep
                self.moved=True


        if self.moved:
            # recompute K
            self.calc_k_now()

            # save the new values
            self.Rsave=np.append(self.Rsave,self.rtips.reshape([1,self.rtips.size]),axis=0)
            self.Ksave=np.append(self.Ksave,self.Know.reshape([1,self.Know.size]),axis=0)

    def update_rupture_tip_mean_threshold(self):
        """
        update the rupture tip location
        step forward one grid point if K>Kmin, 
        don't step if not
        """

        # remember if we've moved
        self.moved=False

        # decide whether to move all locations based on the mean
        if np.mean(self.Know)>self.Kmin:

            if self.N2>1:
                if np.max(self.rtips)<self.rmax:
                    self.rtips=self.rtips+self.xstep
                    self.moved=True
            else:
                if self.propdir in ['both','right']:
                    self.rtips[1]=self.rtips[1]+1
                if self.propdir in ['both','right']:
                    self.rtips[0]=self.rtips[0]-1

        if self.moved:
            # recompute K
            self.calc_k_now()

            # save the new values
            self.Rsave=np.append(self.Rsave,self.rtips.reshape([1,self.rtips.size]),axis=0)
            self.Ksave=np.append(self.Ksave,self.Know.reshape([1,self.Know.size]),axis=0)

            
            
    ####------EXTRACTING RUPTURE PROPERTIES------------------------------####

    def calc_final_properties(self):
        """
        calculate some properties of the rupture
        """

        # area within final rupture
        rfin=self.Rsave[-1,:]
        ii=self.find_inside(rtips=rfin)
        
        # average stress change
        self.smean=np.mean(self.strs[ii])

        # average K, at left and right side
        self.kmean=np.mean(self.Ksave,axis=0)

        # average energy used: G times step
        dx=np.diff(self.Rsave,axis=0)
        dx[:,0]=-dx[:,0]
        self.gmean=np.power(self.Ksave[:-1,:],2)
        self.gmean=np.sum(np.multiply(self.gmean,dx))

        # rupture length
        self.xlen=np.diff(self.Rsave[-1,:])[0]

        # area
        self.area=np.sum(ii)
        
        # rough estimate of moment
        if self.N2==1:
            self.rmoment=self.smean*self.xlen**2
        else:
            self.rmoment=(self.area/np.pi)**2
            self.rmoment=self.rmoment*self.smean*self.area

        # calculate the slip
        self.find_matching_slip()

        # slip-weighted stress drop
        self.sdropslipw=np.dot(self.strs[ii],self.slip[ii])/np.sum(self.slip[ii]) 
   
        # and the diamater
        self.calc_diameter()

        # and the slip-based moment
        iin=self.find_inside()
        self.smoment=np.abs(np.sum(self.slip[iin]))

        # max slip and its location
        iini=np.where(iin.flatten())[0]
        imax=np.argmin(self.slip.flatten()[iini])
        self.maxslip=-self.slip.flatten()[iini[imax]]
        if self.N2==1:
            self.maxsliploc=np.array([self.x[iini[imax]],self.y[0]])
        else:
            self.maxsliploc=np.array([self.x[iini[imax] % self.N],self.y[iini[imax] // self.N]])

        # compute the mean slip
        self.meanslip=np.mean(self.slip[iin])
        if 0==1:
            self.meanslip=self.smoment/self.diameter
        elif 0==1:
            self.meanslip=self.smoment/(0.5*np.pi*(self.diameter/2)**2)
        
            
    def calc_diameter(self,slip_fraction=0.95):
        """
        calculate a centroid and identify the diameter that includes ?% of the slip

        Paramters
        ---------
        slip_fraction :
             fraction of the slip that we want within this diameter

        Calculates
        ----------
        self.centroid :
              the centroid location, in pixels
        self.diameter :
              the diameter, in pixels
        self.limits :
              the limits of the ?% rupture
        """



        if self.y.size==1:
            # first the centroid
            xmn=np.dot(self.x,self.slip)/np.sum(self.slip)
            self.centroid=np.array([xmn,self.y[0]])

            # for 1-D, it's straightforward to just sum the cumulative slip and get the endpoints
            cslip=np.cumsum(self.slip)
            frc=(1.-slip_fraction)/2.
            frc=np.array([frc,1-frc])
            self.limits=np.interp(frc,cslip/cslip[-1],self.x)+np.median(np.diff(self.x))/2.

            # and the diameter
            self.diameter=np.diff(self.limits)
            
        else:
            # first the centroid
            xmn=np.sum(np.dot(self.slip,self.x))/np.sum(self.slip)
            ymn=np.sum(np.dot(self.y,self.slip))/np.sum(self.slip)
            self.centroid=np.array([xmn,ymn])

            # calculate the distances to the centroid
            dstx=np.power(self.x-xmn,2)
            dsty=np.power(self.y-ymn,2)
            dstx,dsty=np.meshgrid(dstx,dsty,indexing='xy')
            dst=(dstx+dsty).flatten()

            # order from the distances
            ix=np.argsort(dst)

            # cumulative sum
            cslip=np.cumsum(self.slip.flatten()[ix])
            dst=np.power(dst[ix],0.5)

            # interpolate to climits
            frc=(1.-slip_fraction)/2.
            frc=np.array([frc,1-frc])
            self.limits=np.interp(frc,cslip/cslip[-1],dst)
            self.limits=np.power(self.limits,0.5)

            # and get diameter
            self.diameter=self.limits[-1]*2


        

    def calc_early_properties(self,xearly=[5,10,20,40,80]):
        """
        compute various properties after rupture has reached certain lengths
        :param         xearly: the lengths early on
        """

        # initialize
        xearly=np.atleast_1d(xearly)
        self.xearly=xearly
        Ne=len(xearly)
        Ntip=self.Ksave.shape[1]
        self.searly=np.ones(Ne,dtype='float')*float('nan')
        self.kearly=np.ones([Ne,Ntip],dtype='float')*float('nan')
        self.gearly=np.ones(Ne,dtype='float')*float('nan')

        # current lengths
        if self.N2==1:
            c=np.diff(self.Rsave,axis=1).flatten()
        else:
            c=np.mean(self.Rsave,axis=1).flatten()

        # where to belong
        ix=np.searchsorted(c,xearly,side='left')
        iok=np.where(ix<c.size)[0]
        ix=ix[iok]

        # average energy used: G times step
        dx=np.diff(self.Rsave,axis=0)
        gmean=np.power(self.Ksave[:-1,:],2)
        gmean=np.cumsum(np.multiply(gmean,dx),axis=0)
        gmean=np.append(np.zeros([1,Ntip]),gmean,axis=0)
        gmean=np.sum(gmean,axis=1)
        
        for k in range(0,ix.size):
            # the tip location
            ixi=ix[k]
            tp=self.Rsave[ixi,:]

            # range of locations that have ruptured
            ii=self.find_inside(rtips=tp)

            # mean stress
            self.searly[k]=np.mean(self.strs[ii])

            # K at those points
            self.kearly[k,:]=self.Ksave[ixi,:]

            # G so far
            self.gearly[k]=gmean[ixi]
            
            
        
            
        
    ####-------RUPTURE CLASS PLOTTING FUNCTIONS--------------------------####
        
    def plot_stress(self,xprof=None,yprof=None,xlm=None,ylm=None,circle_rad=None):
        """
        plot stresses
        just 1-d if there's a 1-d stress, or a map if 2-d
        :param       xprof: x-profiles to plot, if desired and 2-d
        :param       yprof: y-profiles to plot, if desired and 2-d
        :param         xlm: x-limits to consider (default: whole area)
        :param         ylm: y-limits to consider (default: whole area)
        :param  circle_rad: the radius of a circle to plot 
                             (default: None, no circle)

        """

        # just call the other plotting function
        self.plot_stress_or_slip(toplot='stress',xprof=xprof,yprof=yprof,xlm=xlm,ylm=ylm,
                                 circle_rad=circle_rad)

    def plot_slip(self,xprof=None,yprof=None,xlm=None,ylm=None,circle_rad=None):
        """
        plot slip
        just 1-d if there's a 1-d stress, or a map if 2-d
        :param       xprof: x-profiles to plot, if desired and 2-d
        :param       yprof: y-profiles to plot, if desired and 2-d
        :param         xlm: x-limits to consider (default: whole area)
        :param         ylm: y-limits to consider (default: whole area)
        :param  circle_rad: the radius of a circle to plot 
                             (default: None, no circle)

        """

        # just call the other plotting function
        self.plot_stress_or_slip(toplot='slip',xprof=xprof,yprof=yprof,xlm=xlm,ylm=ylm,
                                 circle_rad=circle_rad)

    def plot_stress_or_slip(self,toplot='stress',xprof=None,yprof=None,xlm=None,ylm=None,circle_rad=None):
        """
        plot stresses
        just 1-d if there's a 1-d stress, or a map if 2-d
        :param      toplot: what to plot: 'stress' or 'slip' or 'pstress'
        :param       xprof: x-profiles to plot, if desired and 2-d
        :param       yprof: y-profiles to plot, if desired and 2-d
        :param         xlm: x-limits to consider (default: whole area)
        :param         ylm: y-limits to consider (default: whole area)
        :param  circle_rad: the radius of a circle to plot 
                             (default: None, no circle)

        """

        if self.N2==1:
            xprof,yprof=[],[]
        if xprof is None:
            xprof=self.N2*np.array([1/3,2/3])+self.y[0]
        if yprof is None:
            yprof=self.Np*np.array([1/3,2/3])+self.x[0]
        xprof=np.searchsorted(self.y,np.atleast_1d(xprof))
        yprof=np.searchsorted(self.x,np.atleast_1d(yprof))
        Nprof=np.maximum(len(xprof),len(yprof))
        Nr,Nc=Nprof+1,1+(self.N2>1)
        wrat=np.array([1,0.05])


        if toplot in ['stress','initial stress']:
            vl=self.strs
            lbl='stress'
        elif toplot in ['pstress','stress change']:
            vl=self.pstrs
            lbl='stress'
        elif toplot in ['slip']:
            vl=self.slip
            lbl='slip'
        
        # limits
        slm=[np.min(vl),np.max(vl)]
        slm=np.max(np.abs(slm))*np.array([-1,1])
        if xlm is None:
            xlm=np.array([np.min(self.x),np.max(self.x)])
            xlm=xlm+np.array([-.5,.5])*np.median(np.diff(self.x))
        xlm=np.atleast_1d(xlm)
        if self.N2>1:
            if ylm is None:
                ylm=np.array([np.min(self.y),np.max(self.y)])
                ylm=ylm+np.array([-.5,.5])*np.median(np.diff(self.y))
            ylm=np.atleast_1d(ylm)
            
        # map or 1-d plot
        fsize=(10,5+2.5*Nprof)
        f = plt.figure(figsize=fsize)
        gs,p=gridspec.GridSpec(1,Nc,width_ratios=wrat[0:Nc]),[]
        for gsi in gs:
            p.append(plt.subplot(gsi))
        gs.update(left=0.13,right=0.85)
        gs.update(bottom=0.08,top=0.97)
        gs.update(hspace=0.17,wspace=0.03)
        pm=np.array(p).reshape([1,Nc])
        pc=pm[0,0]

        if self.N2>1:
            hmap=pc.pcolormesh(self.x,self.y,vl,vmin=slm[0],vmax=slm[1],
                               cmap='seismic',shading='nearest')
            cb=plt.colorbar(hmap,cax=pm[0,1])
            pc.set_xlabel('distance along x')
            pc.set_ylabel('distance along y')
            cb.set_label(lbl)
            pc.set_ylim(ylm)
            pc.set_xlim(xlm)
            pc.set_aspect('equal')
        else:
            pc.set_xlabel('distance along x')
            pc.set_ylabel(lbl)
            pc.set_xlim(xlm)
            pc.plot(self.x,vl)
            pc.set_ylim(slm)
            pc.axvline(self.Rsave[-1,0],color='k',linestyle='--',linewidth=0.5)
            pc.axvline(self.Rsave[-1,1],color='k',linestyle='--',linewidth=0.5)
            

        if circle_rad is not None:
            thet=np.linspace(0,2*np.pi,1000)
            pc.plot(circle_rad*np.cos(thet),circle_rad*np.sin(thet),
                    color='k',linestyle='-')
        
        if Nprof>0:
            gs.update(bottom=0.5,top=0.97)
            gs2,p=gridspec.GridSpec(Nprof,Nc,width_ratios=[self.N,self.N2]),[]
            gs2.update(bottom=0.08,top=0.4)
            for gsi in gs2:
                p.append(plt.subplot(gsi))
            gs2.update(left=0.13,right=0.85)
            gs2.update(hspace=0.17,wspace=0.03)
            pm2=np.array(p).reshape([Nprof,Nc])

            for kx in range(0,xprof.size):
                pm2[kx,0].plot(self.x,vl[xprof[kx],:])
                pm2[kx,0].set_xlabel('distance along x')
                pm2[kx,0].set_ylim(slm)
                pm2[kx,0].set_xlim(xlm)
                pm2[kx,0].set_ylabel(lbl)
                if kx<xprof.size-1:
                    pm2[kx,0].set_xticklabels([])
                    pm2[kx,0].set_xlabel('')
                    
                
            for ky in range(0,yprof.size):
                pm2[ky,1].plot(self.y,vl[:,yprof[ky]])
                pm2[ky,1].set_xlabel(lbl)
                pm2[ky,1].set_ylim(slm)
                pm2[ky,1].set_xlim(ylm)
                pm2[ky,1].set_ylabel('')
                pm2[ky,1].set_yticklabels([])

                


    def plot_k_wloc_1D(self):
        """
        plot the evolution of K with tip location over a rupture, for a 1-D fault
        """

        forpres=True
        if forpres:
            lw=3
        else:
            lw=1

        f=plt.figure(figsize=(10,7))
        gs,p=gridspec.GridSpec(2,1),[]
        for gsi in gs:
            p.append(plt.subplot(gsi))
        gs.update(left=0.13,right=0.85)
        gs.update(top=0.97,bottom=0.13)
        gs.update(hspace=0.1,wspace=0.03)
        pm=np.array(p).reshape([2,1])

        cols=['navy','firebrick']

        # bounds
        xlm=self.Rsave[-1,:]
        xlm=xlm+np.array([-1,1])*np.diff(xlm)[0]*.3
        
        # plot the stress profile
        pm[0,0].plot(self.x,self.strs,color='k',linewidth=lw)
        slm=np.max(np.abs(self.strs))*np.array([-1,1])*1.05
        pm[0,0].set_ylim(slm)
        
        # propagation to the right
        if self.propdir in ['right','both']:
            hr,=pm[1,0].plot(self.Rsave[:,1],self.Ksave[:,1],linestyle='-',marker=None,
                       color=cols[1],linewidth=lw-0.5)

        # and to the left
        if self.propdir in ['left','both']:
            hl,=pm[1,0].plot(self.Rsave[:,0],self.Ksave[:,0],linestyle='-',marker=None,
                       color=cols[1],linewidth=lw-0.5)

        # but create scatter plot for both
        t=np.arange(0.,self.Rsave.shape[0])
        hrs=pm[1,0].scatter(self.Rsave[:,1],self.Ksave[:,1],c=t,vmin=0,vmax=t.size,
                            cmap='plasma')
        hls=pm[1,0].scatter(self.Rsave[:,0],self.Ksave[:,0],c=t,vmin=0,vmax=t.size,
                            cmap='plasma')


        klm=np.max(np.abs(self.Ksave))
        pm[1,0].set_ylim(np.array([-.1,1.1])*klm)
            
        for ph in p:
            ph.set_xlim(xlm)
            ph.axvspan(xmin=self.xmin,xmax=self.xstart,color='lightgray',alpha=0.1)
            ph.axvline(self.Rsave[-1,0],color='k',linestyle='--',linewidth=0.5)
            ph.axvline(self.Rsave[-1,1],color='k',linestyle='--',linewidth=0.5)

        pm[1,0].set_xlabel('distance along x')
        pm[0,0].set_ylabel('stress')
        pm[1,0].set_ylabel('$K$')
        pm[1,0].axhline(self.Kmin,linestyle=':',color='k',linewidth=0.5)

        if forpres:
            pm[0,0].set_xticklabels('')
            pm[0,0].tick_params(axis='both',labelsize='x-large')
            pm[1,0].tick_params(axis='both',labelsize='x-large')
            pm[1,0].set_xlabel('distance along x',fontsize='xx-large')
            pm[0,0].set_ylabel('stress',fontsize='xx-large')
            pm[1,0].set_ylabel('$K$',fontsize='xx-large')
            pm[0,0].axhline(0.,linestyle=':',color='k',linewidth=0.5)
            pm[0,0].set_ylim([-2.8,2.8])

    def plot_k_wloc_general(self,itip=None):
        """
        plot the evolution of K with tip location over a rupture
        :param       itip: which tip locations to plot 
                             -1 is the mean
        """

        # tips to plot
        if itip is None:
            itip=np.unique(np.linspace(0,self.Nt-1,4).astype(int))
            itip=np.append([-1],itip)
        itip=np.atleast_1d(itip)
        Nt=itip.size


        f=plt.figure(figsize=(10,7))
        gs,p=gridspec.GridSpec(2,1),[]
        for gsi in gs:
            p.append(plt.subplot(gsi))
        gs.update(left=0.13,right=0.85)
        gs.update(top=0.97,bottom=0.13)
        gs.update(hspace=0.17,wspace=0.03)
        pm=np.array(p).reshape([2,1])

        cols=['red','navy','firebrick','pink','yellow','orange','blue','cyan','green']

        # bounds
        xlm=np.max(np.abs(self.Rsave[-1,:]))
        xlm=xlm*np.array([-.1,1.1])
        ylm=[0]

        h,lbls=[],[]
        for kt in range(0,Nt):
            itp=itip[kt]
            if itp>=0:
                coli=cols[kt % len(cols)]
            else:
                coli='black'
                
            if itp<0:
                K=np.mean(self.Ksave,axis=1)
                R=np.mean(self.Rsave,axis=1)
                lbls.append('mean')
            else:
                K=self.Ksave[:,itp]
                R=self.Rsave[:,itp]
                lbls.append('{:0.0f}'.format(self.atips[itp]*180/np.pi))
            ylm=np.hstack([ylm,np.min(K),np.max(K)])
            hh,=pm[1,0].plot(R,K,color=coli)
            h.append(hh)

            # but create scatter plot for both
            t=np.arange(0.,self.Rsave.shape[0])
            #hrs=pm[1,0].scatter(R,K,c=t,vmin=0,vmax=t.size,cmap='jet')


            # plot the stress profile along this azimuth
            x=R*np.cos(self.atips[itp])
            y=R*np.sin(self.atips[itp])
            ix=np.searchsorted(self.x,x)
            iy=np.searchsorted(self.y,y)
            strs=[self.strs[iy[k],ix[k]] for k in range(0,ix.size)]
            
            pm[0,0].plot(R,strs,color=coli)



        # limits
        slm=np.max(np.abs(self.strs))*np.array([-1,1])*1.05
        pm[0,0].set_ylim(slm)

        klm=np.max(np.abs(ylm))
        pm[1,0].set_ylim(np.array([-.1,1.1])*klm)
            
        for ph in p:
            ph.set_xlim(xlm)
            ph.axvspan(xmin=self.xmin,xmax=self.xstart,color='lightgray',alpha=0.8)
            ph.axvline(self.Rsave[-1,0],color='k',linestyle='--',linewidth=0.5)
            ph.axvline(self.Rsave[-1,1],color='k',linestyle='--',linewidth=0.5)

        pm[1,0].set_xlabel('distance from centre')
        pm[0,0].set_ylabel('stress')
        pm[1,0].set_ylabel('$K$')
        pm[1,0].axhline(self.Kmin,linestyle=':',color='k',linewidth=0.5)
        pm[0,0].set_xticklabels('')

        lg=pm[1,0].legend(h,lbls)
        lg.set_title('azimuth')


def generate_stress(N=4096,N2=1,pdec=0,powref=1,lenref=10,taumax=None,smlen=2,maxatzero=None,meanstress=None):
    """
    :param           N: length of the series
    :param          N2: length of the series in the other direction
    :param        pdec: power-law decay variance ~ (len/lenref)^-pdec
    :param      powref: power at a reference length
    :param      lenref: the reference length, in grid points
    :param      taumax: specify the maximum stress 
    :param       smlen: a length scale to start smoothing
    :param   maxatzero: shift maximum stress to this position
    :param  meanstress: shift the mean stress to this value
                         overrides taumax
    :return       strs: the stress profile
    :return          x: a list of locations for a distance grid
    :return          y: a list of locations for a distance grid
    """

    # make a grid 
    x=np.arange(0,N)
    x=x-N*0.4

    if N2>1:
        # also a y-grid
        y=np.arange(0,N2)
        y=y-N2*0.4
    else:
        y=np.array([0.])

    # frequencies
    freq=np.fft.rfftfreq(N)

    if N2>1:
        freqy=np.fft.fftfreq(N2)
        freqx,freqy=np.meshgrid(freq,freqy)
        freq=np.power(np.power(freqx,2)+np.power(freqy,2),0.5)
        
    # number of wavenumbers
    nvl=int(np.round(np.ceil(N/2+0.5)))
    nvl=freq.size

    # power at each wavelength
    pwr=powref*np.power(lenref*freq,pdec)
    
    # pick with std in each direction
    stds=np.power(pwr,0.5)/2**0.5
    vlf=np.multiply(np.random.randn(nvl).reshape(stds.shape),stds)+\
        1j*np.multiply(np.random.randn(nvl).reshape(stds.shape),stds)

    # except the zero frequency has to be different
    izero=freq==0
    vlf[izero]=np.real(vlf[izero])*(2**0.5)
    
    # but small power at high wavenumbers
    ftype='Butterworth'
    if smlen is not None:
        ipos=~izero
        if ftype.lower() in ['hann']:
            # for a Hann filter
            wgt=np.pi*smlen*np.multiply(freq[ipos],
                                          1-np.power(freq[ipos],2)*smlen**2)
            wgt=np.divide(np.sin(np.pi*smlen*freq[ipos]),wgt)
        elif ftype.lower() in ['gaussian']:
            # for a Gaussian with full-width smlen
            wgt=np.exp(-(smlen/2)**2/2.*np.power(freq[ipos],2))

        elif ftype.lower() in ['butterworth']:
            # Butterworth
            Fc=1/smlen
            wgt=np.power(1+np.power(freq[ipos]/Fc,2),-1)
            wgt[freq[ipos]>Fc*2]=0.

        # multiply coefficients
        vlf[ipos]=np.multiply(vlf[ipos],wgt)

    # and back to the stress profile
    if N2>1:
        strs = np.fft.irfft2(vlf,norm='ortho')
    else:
        strs = np.fft.irfft(vlf,norm='ortho')

    # shift if a maximum stress is desired
    if meanstress is not None:
        strs=strs+(meanstress-np.mean(strs))
    elif taumax is not None:
        strs=strs+(taumax-np.max(strs))

    # shift so the max is at zero?
    if maxatzero is not None:
        if maxatzero is True:
            maxatzero=0.
        izero=np.argmin(np.abs(x-maxatzero))
        if N2==1:
            imax=np.argmax(strs)
            strs=np.roll(strs,izero-imax)
        else:
            imax=np.argmax(np.max(strs,axis=0))
            strs=np.roll(strs,izero-imax,axis=1)
            imax=np.argmax(strs[:,izero])
            izero=np.argmin(np.abs(y-maxatzero))
            strs=np.roll(strs,izero-imax,axis=0)

    return strs,x,y




class collection:
    """
    class to describe a collection of ruptures
    """
    def __init__(self,rupt=None):
        """
        initialize the collection
        :param      rupt: a rupture object
                note the rupture object self.rupt contains 
                most of the paramters of interest
        """

        # create a rupture if not given
        if rupt is None:
            rupt=rupture(N=4096,N2=1)

        self.rupt=rupt

    def collect_ruptures(self,nget=100,param_sampler=None,max_start_attempts=30):
        """
        simulate a collection of ruptures and collect their values
        
        Parameters
        ----------
        nget : int
            number of earthquakes to simulate
        param_sampler : function
            function that returns dictionary of parameters to set for each earthquake:
            - pdec: power-law decay of stress with wavenumber
            - lenref: reference wavelength for stress variations
            - powref: power at reference wavelength
            - xmin: nucleation size
            - smlen: smoothing length
            - meanstress: mean stress
        max_start_attempts : int
            maximum number of attempts to generate a starting stress that nucleates
        """

        # a first simulation
        self.max_start_attempts=int(max_start_attempts)
        #self.rupt.generate_start_attempts(max_attempts=self.max_start_attempts)
        self.rupt.generate_random_stress()
                
        # the rupture object
        rupt=self.rupt
        Nt=len(rupt.rtips)
        
        self.xleft,self.xright=np.array([]),np.array([])
        self.xlen=np.array([])
        self.smean,self.gmean=[],[]
        self.kmean=np.ndarray([0,Nt],dtype=float)
        self.rmoment=[]
        self.smoment=[]
        self.diameter=[]
        self.meanslip=[]

        # note the fault initial conditions
        self.pdec,self.lenref,self.powref=np.array([]),np.array([]),np.array([])
        self.xmin,self.smlen,self.meanstress=np.array([]),np.array([]),np.array([])
        self.N1=np.array([],dtype=int)
        self.N2=np.array([],dtype=int)

        # note some outputs about the fault slip
        self.maxslip=np.array([]) 
        self.maxsliploc=np.ndarray([0,2],dtype=float)
        self.sdropslipw=np.array([])   
    
        # rupture lengths to calculate early on
        self.xearly=np.array([10,20,40,80,160])
        Ne=len(self.xearly)
        self.searly=np.ndarray([0,Ne],dtype=float)
        self.gearly=np.ndarray([0,Ne],dtype=float)
        self.kearly=np.ndarray([0,Ne,Nt],dtype=float)

        # how many tries it took to start
        self.n_start_attempts=np.ndarray([],dtype=int)

        for ctr in range(0,nget):
            #print('Earthquake {:d} of {:d}'.format(ctr,nget))
            if param_sampler is not None:
                # set the parameters
                params = param_sampler()
                for key, value in params.items():
                    setattr(rupt, key, value)

            # generate a stress that will allow rupture
            self.rupt.generate_starting_stress(max_attempts=self.max_start_attempts)

            # and simulate the rupture
            self.rupt.simulate_rupture()

            # compute some average properties
            rupt.calc_final_properties()
            rupt.calc_early_properties(xearly=self.xearly)
            
            # grab rupture endpoints
            self.xleft=np.append(self.xleft,rupt.Rsave[-1,0])
            self.xright=np.append(self.xright,rupt.Rsave[-1,1])
            self.xlen=np.append(self.xlen,np.diff(rupt.Rsave[-1,:])[0])

            # downsample if needed
            kmean,smean,gmean=rupt.kmean,rupt.smean,rupt.gmean
            kearly=rupt.kearly
            if kmean.size>Nt:
                nsamp=int(np.round(kmean.size/Nt))
                kmean=kmean.flatten()[np.arange(0,kmean.size,nsamp)]
                kearly=kearly[:,np.arange(0,Nt*nsamp,nsamp)]
            
            #  mean stress, K, G
            self.smean=np.append(self.smean,rupt.smean)
            self.kmean=np.append(self.kmean,kmean.reshape([1,Nt]),axis=0)
            self.gmean=np.append(self.gmean,rupt.gmean)

            # rough moment
            self.rmoment=np.append(self.rmoment,rupt.rmoment)

            # slip-based moment and diameter
            self.smoment=np.append(self.smoment,rupt.smoment)
            self.meanslip=np.append(self.meanslip,rupt.meanslip)
            self.diameter=np.append(self.diameter,rupt.diameter)

            # earthquake properties early in the rupture
            self.searly=np.append(self.searly,rupt.searly.reshape([1,Ne]),axis=0)
            self.gearly=np.append(self.gearly,rupt.gearly.reshape([1,Ne]),axis=0)
            self.kearly=np.append(self.kearly,kearly.reshape([1,Ne,Nt]),axis=0)

            # number of starting attempts
            self.n_start_attempts=np.append(self.n_start_attempts,rupt.n_start_attempts)

            # fault conditions
            self.pdec=np.append(self.pdec,rupt.pdec)
            self.lenref=np.append(self.lenref,rupt.lenref)
            self.powref=np.append(self.powref,rupt.powref)
            self.xmin=np.append(self.xmin,rupt.xmin)
            self.smlen=np.append(self.smlen,rupt.smlen)
            self.meanstress=np.append(self.meanstress,rupt.meanstress)

            # max slip and location
            self.maxsliploc=np.vstack([self.maxsliploc,rupt.maxsliploc])
            self.maxslip=np.append(self.maxslip,rupt.maxslip)  
            self.sdropslipw=np.append(self.sdropslipw,rupt.sdropslipw)

            # fault size
            self.N1=np.append(self.N1,rupt.N)
            self.N2=np.append(self.N2,rupt.N2)


    def calc_properties(self):
        """
        calculate a few additional properties
        """

        # the slip-based stress drop
        self.sbsdrop=np.divide(self.meanslip,self.diameter)
            
    def grab_value(self,yp):
        """
        :param        yp: name of an attribute to get
        :return      yvl: the values
        :return      ynm: the name in the object dictionary
        :return     ylbl: the label
        """

        # dictionary mapping values to parameter name
        dmap={'stress':'smean','stress drop':'smean','stress change':'smean',
              'k':'kmean','g':'gmean','length':'xlen','c':'xlen','moment':'smoment',
              'radius':'xright','diameter':'diameter','rmoment':'rmoment','meanslip':'meanslip',
              'sbsdrop':'sbsdrop'}

        # labels
        dlbls={'xlen':'final rupture length','smean':'mean stress drop',
               'kmean':'mean K','gmean':'summed G x propagation',
               'rmoment':'moment','xright':'radius','meanslip':'mean slip',
               'sbsdrop':'slip-based stress drop','sdropslipw':'slip-weighted stress drop',
               'maxslip':'maximum slip'} 

        # split in case there is an accompanying index
        yp=yp.split('_')
        yp,ix=yp[0],''.join(yp[1:])

        # the name of the attribute
        ynm = dmap.get(yp.lower(),yp.lower())

        # the values
        yvl=self.__getattribute__(ynm)


        # the label
        ylbl=dlbls.get(ynm,ynm)

        # indexed if needed
        if len(ix):
            ix=int(ix)
            yvl=yvl[:,ix]
            ylbl='{:s}, location {:d}'.format(ylbl,ix)


        return yvl,ynm,ylbl


    
            
    def plot_props(self,xp='length',yp=['stress','K','G']):
        """
        plot the collection of properties
        :param         xp: what to put on the x-axis (default: 'length')
        :param         yp: what to put on the y-axes (default: 'stress', 'K', and 'G')
        """


        # x-values and labels
        xvl,xpar,xlbl=self.grab_value(xp)

        # y-values
        if isinstance(yp,str):
            yp=[yp]
        yvls,ypars,ylbls=[],[],[]
        for k in range(0,len(yp)):
            yvl,ypar,ylbl=self.grab_value(yp[k])
            yvls.append(yvl)
            ypars.append(ypar)
            ylbls.append(ylbl)

        Np=len(yvls)
        f=plt.figure(figsize=(7,3*Np))
        gs,p=gridspec.GridSpec(Np,1),[]
        for gsi in gs:
            p.append(plt.subplot(gsi))
        gs.update(left=0.13,right=0.85)
        gs.update(top=0.97,bottom=0.13)
        gs.update(hspace=0.17,wspace=0.03)
        pm=np.array(p).reshape([Np,1])

        xlm=xvl[np.logical_and(xvl<float('inf'),xvl>0)]
        xlm=np.log(np.array([np.min(xlm),np.max(xlm)]))
        xlm=np.exp(xlm+(xlm-np.mean(xlm))*.1)

        xbn=np.logspace(np.log10(xlm[0]),np.log10(xlm[1]),10)
        xc=np.power(np.multiply(xbn[0:-1],xbn[1:]),0.5)
        sbn2,trash=np.histogram(xvl,bins=xbn)

        
        for k in range(0,Np):
            yvl=yvls[k]

            # multiple dimensions---for K
            if yvl.ndim==2:
                yvl=yvl[:,-1]

            # limits
            ylm=np.abs(yvl)
            ylm=ylm[np.logical_and(ylm<float('inf'),ylm>0)]
            ylm=np.log(np.array([np.min(ylm),np.max(ylm)]))
            ylm=np.exp(ylm+(ylm-np.mean(ylm))*.1)

            ii=yvl>0
            pm[k,0].plot(xvl[ii],yvl[ii],marker='o',linestyle='none',color='lightblue')
            pm[k,0].plot(xvl[~ii],-yvl[~ii],marker='+',linestyle='none',color='lightblue')

            sbn1,trash=np.histogram(xvl,bins=xbn,weights=yvl)
            sbn=np.divide(sbn1,sbn2)
            pm[k,0].plot(xc,sbn,color='k',marker='x',linestyle='none')

            
            pm[k,0].set_xlim(xlm)
            pm[k,0].set_ylim(ylm)
            
            pm[k,0].set_xscale('log')
            pm[k,0].set_yscale('log')
            pm[k,0].set_ylabel(ylbls[k])
            if k==Np-1:
                pm[k,0].set_xlabel(xlbl)
            else:
                pm[k,0].set_xticklabels('')

            self.add_scaling(pm[k,0],xvl,yvl,xpar,ypars[k])

    def add_scaling(self,p,xvl,yvl,xnm,ynm):
        """
        :param          p: handle to plot
        :param        xvl: x-values
        :param        yvl: y-values
        :param        xnm: name of plotted x value
        :param        ynm: name of plotted y value
        """

        # limits
        xlm=np.array(p.get_xlim())
        ylm=np.array(p.get_ylim())

        # medians
        xmd=np.median(xvl)
        ymd=np.median(yvl)

        lw,zorder,ls=0.5,0,'--'
        if 'moment' in xnm and 'gmean' in ynm:
            hs,=p.plot(xlm,ymd*(xlm/xmd),color='k',linestyle=ls,
                       zorder=zorder,linewidth=lw)
        if 'smean' in ynm:
            hs,=p.plot(xlm,[ymd,ymd],color='k',linestyle=ls,
                       zorder=zorder,linewidth=lw)

def estimate_K_change(nget=100,xdiff=[10,20,40,80,160]):
    """
    :param       nget: number of realizations to try
    :param      xdiff: changes in x location
    :return     Kdiff: the change in K over a distance xdiff
                          [nget x xdiff.size]
    :return     xdiff: changes in x location
    """

    # initialize
    xdiff=np.atleast_1d(xdiff)
    Kdiff=np.ndarray([nget,xdiff.size])

    # first realization, just to get sizing
    N=4096
    strs,x,y=generate_stress(N=N)
    iref=x.size-2
    xbf=x[iref]-xdiff
    ibf=np.array([np.argmin(np.abs(x-xbfi)) for xbfi in xbf])
            
    for m in range(0,nget):
        
        # generate stress profile
        strs,x,y=generate_stress(N=N)
            
        # compute K
        K=calc_k(strs,x)

        # grab differences
        Kdiff[m,:]=K[ibf]-K[iref]

    return Kdiff,xdiff
    


def examp_spectra(mag=[1,2,3,4],fc=None,n=2,ftype='brune'):
    """
    :param         mag: magnitudes
    :param          fc: corner frequencies
    :param           n: high-frequency fallofof
    :param       ftype: type of falloff ('sharp' step, or 'brune')
    """

    # choose values
    mag=np.atleast_1d(mag)

    # moments, etc
    mom,rd,cfreq,slipmom=mag2prop(mag,scl='Mw')

    # corner frequencies
    if fc is None:
        fc=cfreq

    # choose some frequencies
    freq=np.arange(0,1000,0.01)

    # initialize displacement amplitude spectra
    damp=np.ndarray([freq.size,len(mag)])
    if ftype in ['sharp']:
        for k in range(0,mag.size):
            ilow=freq<fc[k]
            damp[ilow,k]=mom[k]
            damp[~ilow,k]=mom[k]*np.power(freq[~ilow]/fc[k],-n)
    else:
        for k in range(0,mag.size):
            damp[:,k]=mom[k]*np.power(1+np.power(freq/fc[k],n),-1)
            
    # and get velocity power spectra
    vpow=np.multiply(damp,freq.reshape([freq.size,1]))
    vpow=np.power(vpow,2)

    # go ahead and sum the power
    pwrs=np.sum(vpow,axis=0)

    # and normalize by moment
    pwr_mom=np.divide(pwrs,mom)

    return freq,damp,vpow,mag,fc,pwr_mom


def collect_scaled_energy(n=[1.6,1.8,2,2.3,2.6,3],ftype='brune'):
    """
    :param         n: high-frequency falloffs
    :param     ftype: which falloff type ('brune' or 'sharp')
    :return  pwr_mom: matrix of power to moment ratios,
                         [#mag by #n values]
    :return      mag: the magnitudes plotted
    :return        n: high-frequency falloffs
    """

    n=np.atleast_1d(n)
    mag=np.arange(0,8,0.5)

    # initialize
    pwr_mom=np.ndarray([len(mag),len(n)])

    # for each n
    for k in range(0,n.size):
        freq,damp,vpow,mag,fc,pwr_mom[:,k] = \
            examp_spectra(mag=mag,fc=None,n=n[k],ftype=ftype)

    return pwr_mom,mag,n
    


def mag2prop(mag,scl='Mw',sdrop=3.e6,shmod=3.e10):
    """
    :param      mag:   magnitudes
    :param      scl:   scaling---either a dictionary or string
    :param    sdrop:   assumed stress drop in Pa
    :param    shmod:   shear modulus (default: 3e10)
    :return     mom:   moment in N-m
    :return      rd:   radius in meters
    :return   cfreq:   corner frequency in Hz
    :return    slip:   slip in meters
    """
    
    if isinstance(scl,str):
        # built-in scalings
        scls = {}
        scls['Mw']={'beta':1.5,'ofst':16.1}
        scls['Wyss']={'beta':1.6,'ofst':15.8}
        scls['SJB']={'beta':1.1,'intercept':3.5}
        scls['Parkfield']={'beta':1.2,'intercept':3.5}
        scl=scls.get(scl)
        
    # coefficients
    beta=scl.get('beta',None)
    ofst=scl.get('ofst',None)
    intercept=scl.get('intercept',None)
    
    if ofst is None:
        # need to compute an offset from the Mw intercept
        ofst = 16.1+(1.5-beta)*intercept

    # to numpy array if necessary
    if isinstance(mag,list):
        mag=np.array(mag)

    # log10 of moments in N-m
    mom = beta*mag+ofst-7

    # moment in N-m
    mom = np.power(10,mom)
    
    # radius cubed, for a circular crack
    rd = 7./16.*mom/sdrop
    rd = np.power(rd,1./3.)

    # corner frequency
    # see shearer, 2006 and madariaga, 1976
    cfreq = np.power(mom/sdrop,-1./3.)
    cfreq = 0.42*3.5e3*cfreq

    # slip

    slip = 1.134*sdrop/shmod*rd
    
    return mom,rd,cfreq,slip


#----BEGIN FOR CALCULATING STRESSES----------------------------------


def getstiffness(N1,N2,dx1,dx2,shmod,pr):
    """
    :param     N1: number of points along first dimension 
    :param     N2: number of points along second dimension 
    :param    dx1: spacing along first dimension
    :param    dx2: spacing along second dimension
    :param  shmod: shear modulus
    :param     pr: Poisson's ratio
    """

    if N2>1:
        # for 2-D
        
        # wavenumbers along the first dimension
        k1=np.fft.fftfreq(n=N1,d=dx1).reshape([N1,1])
        
        # wavenumbers along the second dimension
        k2=np.fft.rfftfreq(n=N2,d=dx2)
        k2=k2.reshape([1,k2.size])
        
        # stiffness
        lamb = shmod*2*pr/(1-2*pr)
        stif = np.power(k1,2)+np.power(k2,2)
        stif[0,0]=float('inf')
        stif = np.divide(0.5*shmod,np.power(stif,0.5))
        stif2 = 2*(lamb+shmod)/(lamb+2*shmod)*np.power(k1,2)+np.power(k2,2)
        stif = np.multiply(stif,stif2)
        stif[0,0]=0

    else:
        # for 1-D

        # wavenumbers along the first dimension
        k1=np.fft.rfftfreq(n=N1,d=dx1)
        
        # wavenumbers along the second dimension
        k2=0.
        
        # stiffness
        lamb = shmod*2*pr/(1-2*pr)
        stif = np.power(k1,2)+np.power(k2,2)
        stif[0]=float('inf')
        stif = np.divide(0.5*shmod,np.power(stif,0.5))
        stif2 = 2*(lamb+shmod)/(lamb+2*shmod)*np.power(k1,2)+np.power(k2,2)
        stif = np.multiply(stif,stif2)
        stif[0]=0

    k1,k2=np.atleast_1d(k1).flatten(),np.atleast_1d(k2).flatten()

    # all negative
    stif = -stif

    return stif,k1,k2



def taudot_FD_1d(vel,stif):
    """
    calculate stress from slip or stressing rates from slip rate,
    using the Fourier domain method
    :param     vel: slip rates (or slip)
    :param    stif: stiffnesses at each frequency
    :return   tdot: stressing rate (or stress)
    """

    # FFT 
    fvel = np.fft.rfft(vel.flatten())

    # multiply
    tdot = np.multiply(fvel,stif)

    # IFFT 
    tdot = np.fft.irfft(tdot).flatten()

    return tdot



def slipdot_FD_1d(tdot,stif):
    """
    calculate slip from slip or slip rate from stressing rates,
    using the Fourier domain method
    :param    tdot: stressing rate (or stress)
    :param    stif: stiffnesses at each frequency
    :return    vel: slip rates (or slip)
    """

    # FFT 
    tdot = np.fft.rfft(tdot.flatten())

    # divide by stiffness
    vel = np.zeros(tdot.size,dtype=complex)
    vel[1:] = np.divide(tdot[1:],stif.flatten()[1:])

    # IFFT 
    vel = np.fft.irfft(vel).flatten()

    return vel



def taudot_FD_2d(vel,stif):
    """
    calculate stress from slip or stressing rates from slip rate
    using the Fourier domain method
    :param     vel: slip rates (or slip)
    :param    stif: stiffnesses at each frequency
    :return   tdot: stressing rate (or stress)
    """

    # FFT 
    fvel = np.fft.rfft2(vel)

    # multiply
    tdot = np.multiply(fvel,stif)

    # IFFT 
    tdot = np.fft.irfft2(tdot)

    return tdot

def slipdot_FD_2d(tdot,stif):
    """
    calculate slip from stress or slip rate from stressing rate
    using the Fourier domain method
    :param    tdot: stressing rate (or stress)
    :param    stif: stiffnesses at each frequency
    :return    vel: slip rates (or slip)
    """

    # FFT 
    tdot = np.fft.rfft2(tdot)

    # multiply
    vel=np.zeros(tdot.shape,dtype=complex)
    ii=stif!=0
    vel[ii]=np.divide(tdot[ii],stif[ii])

    # IFFT 
    vel = np.fft.irfft2(vel)

    return vel



#----END FOR CALCULATING STRESSES----------------------------------


#----BEGIN INPUT-OUTPUT PROPERTIES---------------------------------

def extract_from_file(filename=None, i1=None, i2=None, parameters=None, justquakes=True,
                      justpartial=True,delnans=True,positive_values=['sdropslipw']):
    """
    read the values saved from HDF5 format
    and do some extraction of parameters if needed
    
    Parameters
    ----------
    filename :
         the file name to read from (must be .h5 or .hdf5)
    i1 :
         starting index for subset reading (default: None, read all)
    i2 :
         ending index for subset reading (default: None, read all)
    parameters :
         list of parameters to read (default: None, read all)
    justquakes :
         only return parameters from earthquakes that actually had ruptures
    justpartial :
         only return parameters from earthquakes that stopped within the rupture area
    delnans :
         remove entries with NaNs or infinite values in any parameter (default: True)
    positive_values :
         list of parameters that must be positive (default: ['sdropslipw'])

    Returns
    -------
    hdr :
         the names of the values
    vls :
         the parameter values as a dictionary
    """

    if parameters is not None:
        # some parameters are derived parameters
        # identify which additional parameters are needed
        params_to_read = []

        # map of derived parameters to required base parameters
        parmap={}
        parmap['width']=['xright','xleft']
        parmap['directivity']=['xright','xleft']
        parmap['earthquake']=['xright','xleft','xmin'] 
        parmap['straindrop']=['meanslip','xleft','xright']
        parmap['maxsliplocn_left']=['maxsliploc_0','xleft','xright']
        parmap['maxsliplocn_cent']=['maxsliploc_0','xleft','xright']
        parmap['maxslipn']=['maxslip','meanslip']
        parmap['diametern']=['diameter','xright','xleft']


        # check if any derived parameters are requested
        for p in parameters:
            # if it's a logged value
            if p[0:4]=='log_':
                p=p[4:]
                positive_values=positive_values+[p]
            # and get the value
            params_to_read=params_to_read+parmap.get(p, [p])

        # make sure we have the earthquake info if needed
        if justquakes:
            params_to_read=params_to_read+['xright','xleft','xmin'] 
        if justpartial:
            params_to_read=params_to_read+['xright','xleft','N1'] 

        # make sure we have the positive values if needed
        if isinstance(positive_values,str):
            positive_values=[positive_values]
        for pv in positive_values:
            params_to_read=params_to_read+parmap.get(pv, [pv])

        # remove duplicates
        params_to_read=list(set(params_to_read))

    else:
        # read everything
        params_to_read=None

    # read the base parameters from file
    hdr, vlsi = read_from_file(filename=filename, i1=i1, i2=i2, parameters=params_to_read)

    # grab all parameters if desired
    if parameters is None:
        parameters=hdr

    # exclude non-earthquake outputs if desired
    if justquakes:
        iok=((vlsi['xright'] - vlsi['xleft']) > 1.5*vlsi['xmin']).astype(bool)
    else:
        iok=np.ones(vlsi[list(vlsi.keys())[0]].shape,dtype=bool)
    if justpartial:
        iok=np.logical_and(iok,
                           ((vlsi['xright'] - vlsi['xleft']) < 0.95*vlsi['N1']).astype(bool))
    if delnans:
        for ky in vlsi.keys():
            iok=np.logical_and(iok,np.isfinite(vlsi[ky]))
    if len(positive_values):
        for ky in positive_values:
            vl=get_value(vlsi,ky)
            iok=np.logical_and(iok,vl>0)

    # now compute derived parameters if needed
    vls = {}
    for pfull in parameters:
        # value to get
        if pfull[0:4]=='log_':
            p=pfull[4:]
        else:
            p=pfull

        # get the value
        vls[pfull] = get_value(vlsi,p)[iok]
        
        # log if needed
        if pfull[0:4]=='log_':
            vls[pfull] = np.log(vls[pfull])

    return hdr, vls

def get_value(vlsi,p):
    """
    Parameters
    vlsi :
         dictionary of parameter values
    p :
         parameter name 
    Returns
    -------
    vl :
         the parameter values   
    """

    # compute derived parameters
    if p == 'width':
        vl  = vlsi['xright'] - vlsi['xleft']
    elif p == 'earthquake':
        vl = ((vlsi['xright'] - vlsi['xleft']) > 1.5*vlsi['xmin']).astype(int)
    elif p == 'straindrop':
        vl = vlsi['meanslip'] / (vlsi['xright'] - vlsi['xleft'])
    elif p == 'directivity':
        vl = np.divide(np.maximum(np.abs(vlsi['xleft']),np.abs(vlsi['xright'])),
                           0.5*(vlsi['xright'] - vlsi['xleft']))-1.
    elif p == 'maxsliplocn_left':
        vl = np.divide(vlsi['maxsliploc_0']-vlsi['xleft'],
                            vlsi['xright']-vlsi['xleft'])
    elif p == 'maxsliplocn_cent':
        vl = np.divide(vlsi['maxsliploc_0'],
                       vlsi['xright']-vlsi['xleft'])
    elif p == 'maxslipn':
        vl = -np.divide(vlsi['maxslip'],vlsi['meanslip'])
    elif p == 'diametern':
        vl = np.divide(vlsi['diameter'],vlsi['xright']-vlsi['xleft'])
    else:
        # original parameter
        vl = vlsi[p]

    return vl


def read_from_file(filename=None, i1=None, i2=None, parameters=None):
    """
    read the values saved from HDF5 format
    
    Parameters
    ----------
    filename :
         the file name to read from (must be .h5 or .hdf5)
    i1 :
         starting index for subset reading (default: None, read all)
    i2 :
         ending index for subset reading (default: None, read all)
    parameters :
         list of parameters to read (default: None, read all)

    Returns
    -------
    hdr :
         the names of the values
    vls :
         the parameter values as a dictionary
    """
    
    if filename is None:
        raise ValueError("filename must be specified")
    
    # ensure filename has proper extension
    if not (filename.endswith('.h5') or filename.endswith('.hdf5')):
        raise ValueError("filename must have .h5 or .hdf5 extension")
    
    # read HDF5 file
    try:
        with h5py.File(filename, 'r') as f:
            if 'rupture_data' not in f:
                raise ValueError("No 'rupture_data' group found in HDF5 file")
            
            group = f['rupture_data']
            
            # get parameter names from metadata if needed and available
            if parameters is not None:
                # if the desired parameters are specified
                hdr = parameters
            else:
                # fallback: get all dataset names
                hdr = list(group.keys())
            
            # read datasets into a dictionary with optional slicing
            vls = {}
            for key in hdr:
                dataset = group[key]
                if i1 is not None and i2 is not None:
                    # read subset using HDF5 slicing for efficiency
                    vls[key] = dataset[i1:i2]
                elif i1 is not None:
                    # read from i1 to end
                    vls[key] = dataset[i1:]
                elif i2 is not None:
                    # read from start to i2
                    vls[key] = dataset[:i2]
                else:
                    # read all data
                    vls[key] = dataset[:]
            
            return hdr, vls
            
    except Exception as e:
        print(f"Error reading HDF5 file: {e}")
        raise

def write_to_file(rcol, filename=None, newfile=False, params=None):
    """
    write the collection of parameters to an HDF5 file
    Parameters
    ----------
    rcol :
         a collection of rupture properties
    filename :
         file to write to (should have .h5 or .hdf5 extension)
    newfile :
         if the file should be created new (overwrites existing)
    params :
         the list of parameter values to write
    """
    
    if filename is None:
        raise ValueError("filename must be specified")
    
    if params is None:
        raise ValueError("params list must be specified")
    
    # ensure filename has proper extension
    if not (filename.endswith('.h5') or filename.endswith('.hdf5')):
        filename = filename + '.h5'
    
    # determine file mode
    mode = 'w' if newfile else 'a'
    
    try:
        with h5py.File(filename, mode) as f:
            # create a group for this dataset if it doesn't exist
            if 'rupture_data' not in f:
                group = f.create_group('rupture_data')
            else:
                group = f['rupture_data']
            
            # collect the values from the rupture collection
            for param in params:
                try:
                    data = rcol.__getattribute__(param)
                    
                    # handle multi-dimensional arrays
                    if data.ndim > 1:
                        # for multi-dimensional data, save each column separately
                        for col_idx in range(data.shape[1]):
                            param_name = f'{param}_{col_idx}'
                            col_data = data[:, col_idx]
                            
                            if param_name in group:
                                # efficiently append to existing resizable dataset
                                dataset = group[param_name]
                                old_size = dataset.shape[0]
                                new_size = old_size + len(col_data)
                                dataset.resize((new_size,))
                                dataset[old_size:new_size] = col_data
                            else:
                                # create new resizable dataset
                                maxshape = (None,)  # unlimited size
                                group.create_dataset(param_name, data=col_data, 
                                                   maxshape=maxshape, chunks=True)
                    else:
                        # for 1D data
                        if param in group:
                            # efficiently append to existing resizable dataset
                            dataset = group[param]
                            old_size = dataset.shape[0]
                            new_size = old_size + len(data)
                            dataset.resize((new_size,))
                            dataset[old_size:new_size] = data
                        else:
                            # create new resizable dataset
                            maxshape = (None,)  # unlimited size
                            group.create_dataset(param, data=data,
                                              maxshape=maxshape, chunks=True)
                                              
                except AttributeError:
                    print(f"Warning: parameter {param} not found in collection")
                    continue
                    
            # store parameter list as metadata
            group.attrs['parameter_list'] = [str(p).encode('utf-8') for p in params]
            
    except Exception as e:
        print(f"Error writing to HDF5 file: {e}")
        raise
        


#----END INPUT-OUTPUT PROPERTIES-----------------------------------





