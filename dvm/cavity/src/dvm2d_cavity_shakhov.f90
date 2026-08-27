program dvm2d_cavity_shakhov
  implicit none
  integer, parameter :: dp = selected_real_kind(15, 307)
  real(dp), parameter :: pi = 3.141592653589793238462643383279502884197_dp
  real(dp), parameter :: eps = 1.0e-300_dp

  integer :: nx, ny, nv, steps, min_steps, log_every, save_every
  real(dp) :: vmin, vmax, kn, lid_u, wall_T, omega, pr, tau_scale, cfl, tol, floor_val
  character(len=32) :: model
  character(len=256) :: out_prefix
  logical :: converged

  real(dp) :: dx, dy, du, dv, dt, vmax_abs, time_now, final_res
  integer :: it, last_iter

  real(dp), allocatable :: cu(:), cv(:), wu(:), wv(:), w(:,:)
  real(dp), allocatable :: x(:,:), y(:,:)
  real(dp), allocatable :: h(:,:,:,:), b(:,:,:,:), hadv(:,:,:,:), badv(:,:,:,:)
  real(dp), allocatable :: rho(:,:), ux(:,:), uy(:,:), temp(:,:), press(:,:), qx(:,:), qy(:,:)
  real(dp), allocatable :: thetax(:,:), thetay(:,:), thetaz(:,:), sigxx(:,:), sigyy(:,:), sigxy(:,:)
  real(dp), allocatable :: m3x(:,:), m3y(:,:), m4x(:,:), m4y(:,:), sx(:,:), sy(:,:), kx(:,:), ky(:,:)
  real(dp), allocatable :: rho_old(:,:), ux_old(:,:), uy_old(:,:), temp_old(:,:)

  namelist /params/ nx, ny, nv, vmin, vmax, kn, lid_u, wall_T, omega, pr, tau_scale, &
       cfl, tol, floor_val, steps, min_steps, log_every, save_every, model, out_prefix

  call set_defaults()
  call read_input()

  if (mod(nv-1,4) /= 0) then
     nv = (nv/4)*4 + 1
     write(*,*) 'Adjusted nv to Boole-compatible value:', nv
  end if

  allocate(cu(nv), cv(nv), wu(nv), wv(nv), w(nv,nv))
  call boole_grid(nv, vmin, vmax, cu, wu)
  call boole_grid(nv, vmin, vmax, cv, wv)
  call make_weight(nv, wu, wv, w)

  dx = 1.0_dp / real(nx, dp)
  dy = 1.0_dp / real(ny, dp)
  vmax_abs = max(maxval(abs(cu)), maxval(abs(cv)))
  dt = cfl / (vmax_abs/dx + vmax_abs/dy + eps)

  allocate(x(nx,ny), y(nx,ny))
  allocate(h(nx,ny,nv,nv), b(nx,ny,nv,nv), hadv(nx,ny,nv,nv), badv(nx,ny,nv,nv))
  allocate(rho(nx,ny), ux(nx,ny), uy(nx,ny), temp(nx,ny), press(nx,ny), qx(nx,ny), qy(nx,ny))
  allocate(thetax(nx,ny), thetay(nx,ny), thetaz(nx,ny), sigxx(nx,ny), sigyy(nx,ny), sigxy(nx,ny))
  allocate(m3x(nx,ny), m3y(nx,ny), m4x(nx,ny), m4y(nx,ny), sx(nx,ny), sy(nx,ny), kx(nx,ny), ky(nx,ny))
  allocate(rho_old(nx,ny), ux_old(nx,ny), uy_old(nx,ny), temp_old(nx,ny))

  call init_geometry()
  call init_distribution()
  call compute_moments_all(h, b)
  rho_old = rho; ux_old = ux; uy_old = uy; temp_old = temp

  open(unit=20, file=trim(out_prefix)//'.hst', status='replace', action='write')
  write(20,*) 'VARIABLES = iter, sim_time, dt, res_rho, res_u, res_v, res_T'

  write(*,*) 'DVM cavity run'
  write(*,*) 'nx,ny,nv=', nx, ny, nv
  write(*,*) 'model=', trim(model), ' Kn=', kn, ' lid_u=', lid_u, ' dt=', dt

  converged = .false.
  final_res = huge(1.0_dp)
  last_iter = 0

  do it = 1, steps
     last_iter = it
     call advect_step()
     call collide_step()
     call compute_moments_all(h, b)
     time_now = real(it, dp)*dt

     if (mod(it, log_every) == 0 .or. it == 1) then
        call residual_and_log(it, time_now, final_res)
        if (it >= min_steps .and. final_res < tol) then
           converged = .true.
           write(*,*) 'CONVERGED at iter=', it, ' final_res=', final_res
           exit
        end if
     end if

     if (save_every > 0 .and. mod(it, save_every) == 0) then
        call write_all_outputs(trim(out_prefix)//'_checkpoint_'//trim(int_to_str(it)))
     end if
  end do

  close(20)
  call write_all_outputs(trim(out_prefix))
  call write_metadata(last_iter, real(last_iter,dp)*dt, converged, final_res)
  write(*,*) 'DONE. final iter=', last_iter, ' time=', real(last_iter,dp)*dt, ' final_res=', final_res

contains

  subroutine set_defaults()
    nx = 45; ny = 45; nv = 33
    vmin = -5.0_dp; vmax = 5.0_dp
    kn = 0.075_dp; lid_u = 0.1_dp; wall_T = 1.0_dp
    omega = 0.81_dp; pr = 2.0_dp/3.0_dp; tau_scale = 1.0_dp
    cfl = 0.45_dp; tol = 1.0e-7_dp; floor_val = 0.0_dp
    steps = 50000; min_steps = 3000; log_every = 100; save_every = 10000
    model = 'shakhov'
    out_prefix = 'cavity_dvm'
  end subroutine set_defaults

  subroutine read_input()
    integer :: ios
    open(unit=10, file='dvm_cavity.in', status='old', action='read', iostat=ios)
    if (ios == 0) then
       read(10, nml=params)
       close(10)
       write(*,*) 'Read input file: dvm_cavity.in'
    else
       write(*,*) 'No dvm_cavity.in found. Using defaults.'
    end if
  end subroutine read_input

  subroutine boole_grid(n, a, bnd, xg, wg)
    integer, intent(in) :: n
    real(dp), intent(in) :: a, bnd
    real(dp), intent(out) :: xg(n), wg(n)
    real(dp) :: hh
    integer :: i, i0
    real(dp), dimension(5) :: coeff
    hh = (bnd-a)/real(n-1,dp)
    do i=1,n
       xg(i) = a + real(i-1,dp)*hh
       wg(i) = 0.0_dp
    end do
    coeff = (/7.0_dp, 32.0_dp, 12.0_dp, 32.0_dp, 7.0_dp/) * (2.0_dp*hh/45.0_dp)
    do i0 = 1, n-1, 4
       wg(i0:i0+4) = wg(i0:i0+4) + coeff
    end do
  end subroutine boole_grid

  subroutine make_weight(n, wu, wv, ww)
    integer, intent(in) :: n
    real(dp), intent(in) :: wu(n), wv(n)
    real(dp), intent(out) :: ww(n,n)
    integer :: i,j
    do j=1,n
       do i=1,n
          ww(i,j) = wu(i)*wv(j)
       end do
    end do
  end subroutine make_weight

  subroutine init_geometry()
    integer :: i,j
    do j=1,ny
       do i=1,nx
          x(i,j) = (real(i,dp)-0.5_dp)/real(nx,dp)
          y(i,j) = (real(j,dp)-0.5_dp)/real(ny,dp)
       end do
    end do
  end subroutine init_geometry

  subroutine init_distribution()
    integer :: i,j
    do j=1,ny
       do i=1,nx
          call set_maxwellian_cell(1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp, h(i,j,:,:), b(i,j,:,:))
       end do
    end do
  end subroutine init_distribution

  subroutine set_maxwellian_cell(r0, u0, v0, T0, hh, bb)
    real(dp), intent(in) :: r0, u0, v0, T0
    real(dp), intent(out) :: hh(nv,nv), bb(nv,nv)
    integer :: ku, kv
    real(dp) :: mass, val, scale
    mass = 0.0_dp
    do kv=1,nv
       do ku=1,nv
          val = r0/(pi*T0) * exp(-((cu(ku)-u0)**2 + (cv(kv)-v0)**2)/T0)
          hh(ku,kv) = val
          mass = mass + val*w(ku,kv)
       end do
    end do
    scale = r0/(mass + eps)
    do kv=1,nv
       do ku=1,nv
          hh(ku,kv) = scale*hh(ku,kv)
          bb(ku,kv) = 0.5_dp*T0*hh(ku,kv)
       end do
    end do
  end subroutine set_maxwellian_cell

  real(dp) function wall_unit_M(ku, kv, uw, vw, Tw)
    integer, intent(in) :: ku, kv
    real(dp), intent(in) :: uw, vw, Tw
    wall_unit_M = 1.0_dp/(pi*Tw) * exp(-((cu(ku)-uw)**2 + (cv(kv)-vw)**2)/Tw)
  end function wall_unit_M

  real(dp) function diffuse_rho_wall(hadj, side, uw, vw, Tw)
    real(dp), intent(in) :: hadj(nv,nv)
    character(len=*), intent(in) :: side
    real(dp), intent(in) :: uw, vw, Tw
    integer :: ku, kv
    real(dp) :: numer, denom, M
    numer = 0.0_dp; denom = 0.0_dp
    select case(trim(side))
    case('left')
       do kv=1,nv; do ku=1,nv
          if (cu(ku) > 0.0_dp) then
             M = wall_unit_M(ku,kv,uw,vw,Tw)
             denom = denom + cu(ku)*M*w(ku,kv)
          else if (cu(ku) < 0.0_dp) then
             numer = numer - cu(ku)*hadj(ku,kv)*w(ku,kv)
          end if
       end do; end do
    case('right')
       do kv=1,nv; do ku=1,nv
          if (cu(ku) < 0.0_dp) then
             M = wall_unit_M(ku,kv,uw,vw,Tw)
             denom = denom + cu(ku)*M*w(ku,kv)
          else if (cu(ku) > 0.0_dp) then
             numer = numer - cu(ku)*hadj(ku,kv)*w(ku,kv)
          end if
       end do; end do
    case('bottom')
       do kv=1,nv; do ku=1,nv
          if (cv(kv) > 0.0_dp) then
             M = wall_unit_M(ku,kv,uw,vw,Tw)
             denom = denom + cv(kv)*M*w(ku,kv)
          else if (cv(kv) < 0.0_dp) then
             numer = numer - cv(kv)*hadj(ku,kv)*w(ku,kv)
          end if
       end do; end do
    case('top')
       do kv=1,nv; do ku=1,nv
          if (cv(kv) < 0.0_dp) then
             M = wall_unit_M(ku,kv,uw,vw,Tw)
             denom = denom + cv(kv)*M*w(ku,kv)
          else if (cv(kv) > 0.0_dp) then
             numer = numer - cv(kv)*hadj(ku,kv)*w(ku,kv)
          end if
       end do; end do
    end select
    diffuse_rho_wall = max(numer/(denom + eps), 1.0e-12_dp)
  end function diffuse_rho_wall

  subroutine advect_step()
    real(dp), allocatable :: rhoL(:), rhoR(:), rhoB(:), rhoT(:)
    integer :: i,j,ku,kv
    real(dp) :: fL, fR, fB, fT, gL, gR, gB, gT
    real(dp) :: ML, MR, MB, MT
    allocate(rhoL(ny), rhoR(ny), rhoB(nx), rhoT(nx))

    do j=1,ny
       rhoL(j) = diffuse_rho_wall(h(1,j,:,:), 'left', 0.0_dp, 0.0_dp, wall_T)
       rhoR(j) = diffuse_rho_wall(h(nx,j,:,:), 'right', 0.0_dp, 0.0_dp, wall_T)
    end do
    do i=1,nx
       rhoB(i) = diffuse_rho_wall(h(i,1,:,:), 'bottom', 0.0_dp, 0.0_dp, wall_T)
       rhoT(i) = diffuse_rho_wall(h(i,ny,:,:), 'top', lid_u, 0.0_dp, wall_T)
    end do

    !$omp parallel do collapse(4) private(i,j,ku,kv,fL,fR,fB,fT,gL,gR,gB,gT,ML,MR,MB,MT)
    do kv=1,nv
       do ku=1,nv
          do j=1,ny
             do i=1,nx
                ! x-left face
                if (i == 1) then
                   if (cu(ku) >= 0.0_dp) then
                      ML = rhoL(j)*wall_unit_M(ku,kv,0.0_dp,0.0_dp,wall_T)
                      fL = cu(ku)*ML
                      gL = cu(ku)*(0.5_dp*wall_T*ML)
                   else
                      fL = cu(ku)*h(i,j,ku,kv)
                      gL = cu(ku)*b(i,j,ku,kv)
                   end if
                else
                   if (cu(ku) >= 0.0_dp) then
                      fL = cu(ku)*h(i-1,j,ku,kv)
                      gL = cu(ku)*b(i-1,j,ku,kv)
                   else
                      fL = cu(ku)*h(i,j,ku,kv)
                      gL = cu(ku)*b(i,j,ku,kv)
                   end if
                end if

                ! x-right face
                if (i == nx) then
                   if (cu(ku) >= 0.0_dp) then
                      fR = cu(ku)*h(i,j,ku,kv)
                      gR = cu(ku)*b(i,j,ku,kv)
                   else
                      MR = rhoR(j)*wall_unit_M(ku,kv,0.0_dp,0.0_dp,wall_T)
                      fR = cu(ku)*MR
                      gR = cu(ku)*(0.5_dp*wall_T*MR)
                   end if
                else
                   if (cu(ku) >= 0.0_dp) then
                      fR = cu(ku)*h(i,j,ku,kv)
                      gR = cu(ku)*b(i,j,ku,kv)
                   else
                      fR = cu(ku)*h(i+1,j,ku,kv)
                      gR = cu(ku)*b(i+1,j,ku,kv)
                   end if
                end if

                ! y-bottom face
                if (j == 1) then
                   if (cv(kv) >= 0.0_dp) then
                      MB = rhoB(i)*wall_unit_M(ku,kv,0.0_dp,0.0_dp,wall_T)
                      fB = cv(kv)*MB
                      gB = cv(kv)*(0.5_dp*wall_T*MB)
                   else
                      fB = cv(kv)*h(i,j,ku,kv)
                      gB = cv(kv)*b(i,j,ku,kv)
                   end if
                else
                   if (cv(kv) >= 0.0_dp) then
                      fB = cv(kv)*h(i,j-1,ku,kv)
                      gB = cv(kv)*b(i,j-1,ku,kv)
                   else
                      fB = cv(kv)*h(i,j,ku,kv)
                      gB = cv(kv)*b(i,j,ku,kv)
                   end if
                end if

                ! y-top face
                if (j == ny) then
                   if (cv(kv) >= 0.0_dp) then
                      fT = cv(kv)*h(i,j,ku,kv)
                      gT = cv(kv)*b(i,j,ku,kv)
                   else
                      MT = rhoT(i)*wall_unit_M(ku,kv,lid_u,0.0_dp,wall_T)
                      fT = cv(kv)*MT
                      gT = cv(kv)*(0.5_dp*wall_T*MT)
                   end if
                else
                   if (cv(kv) >= 0.0_dp) then
                      fT = cv(kv)*h(i,j,ku,kv)
                      gT = cv(kv)*b(i,j,ku,kv)
                   else
                      fT = cv(kv)*h(i,j+1,ku,kv)
                      gT = cv(kv)*b(i,j+1,ku,kv)
                   end if
                end if

                hadv(i,j,ku,kv) = max(h(i,j,ku,kv) - dt/dx*(fR-fL) - dt/dy*(fT-fB), floor_val)
                badv(i,j,ku,kv) = max(b(i,j,ku,kv) - dt/dx*(gR-gL) - dt/dy*(gT-gB), floor_val)
             end do
          end do
       end do
    end do
    !$omp end parallel do

    deallocate(rhoL, rhoR, rhoB, rhoT)
  end subroutine advect_step

  real(dp) function mu_ref_from_kn(kn0)
    real(dp), intent(in) :: kn0
    real(dp) :: alpha, omega_ref
    alpha = 1.0_dp
    omega_ref = 0.5_dp
    mu_ref_from_kn = 5.0_dp*(alpha+1.0_dp)*(alpha+2.0_dp)*sqrt(pi) / &
         (4.0_dp*alpha*(5.0_dp-2.0_dp*omega_ref)*(7.0_dp-2.0_dp*omega_ref)) * kn0
  end function mu_ref_from_kn

  subroutine collide_step()
    integer :: i,j,ku,kv
    real(dp) :: mu_ref, tau, ratio, Hraw, Braw, mass_t, scale, corr_h, corr_b
    real(dp) :: cx, cy, c2, theta, dotq, Acoef, pcell
    mu_ref = mu_ref_from_kn(kn)

    call compute_moments_all(hadv, badv)

    !$omp parallel do collapse(2) private(i,j,ku,kv,tau,ratio,Hraw,Braw,mass_t,scale,cx,cy,c2,theta,dotq,Acoef,pcell,corr_h,corr_b)
    do j=1,ny
       do i=1,nx
          tau = tau_scale * 2.0_dp*mu_ref*max(temp(i,j),1.0e-10_dp)**(1.0_dp-omega)/(rho(i,j)+eps)
          tau = max(tau, 1.0e-12_dp)
          ratio = dt/tau
          theta = 0.5_dp*max(temp(i,j),1.0e-10_dp)
          pcell = 0.5_dp*rho(i,j)*max(temp(i,j),1.0e-10_dp)
          mass_t = 0.0_dp
          do kv=1,nv
             do ku=1,nv
                cx = cu(ku)-ux(i,j)
                cy = cv(kv)-uy(i,j)
                c2 = cx*cx + cy*cy
                Hraw = rho(i,j)/(pi*temp(i,j)) * exp(-c2/temp(i,j))
                if (trim(model) == 'shakhov') then
                   dotq = cx*qx(i,j) + cy*qy(i,j)
                   Acoef = (1.0_dp-pr)*dotq/(5.0_dp*pcell*theta + eps)
                   corr_h = 1.0_dp + Acoef*(c2/theta - 4.0_dp)
                   Hraw = max(Hraw*corr_h, floor_val)
                end if
                mass_t = mass_t + Hraw*w(ku,kv)
             end do
          end do
          scale = rho(i,j)/(mass_t+eps)
          do kv=1,nv
             do ku=1,nv
                cx = cu(ku)-ux(i,j)
                cy = cv(kv)-uy(i,j)
                c2 = cx*cx + cy*cy
                Hraw = rho(i,j)/(pi*temp(i,j)) * exp(-c2/temp(i,j))
                Braw = 0.5_dp*temp(i,j)*Hraw
                if (trim(model) == 'shakhov') then
                   dotq = cx*qx(i,j) + cy*qy(i,j)
                   Acoef = (1.0_dp-pr)*dotq/(5.0_dp*pcell*theta + eps)
                   corr_h = 1.0_dp + Acoef*(c2/theta - 4.0_dp)
                   corr_b = 1.0_dp + Acoef*(c2/theta - 2.0_dp)
                   Hraw = max(Hraw*corr_h, floor_val)
                   Braw = max(Braw*corr_b, floor_val)
                end if
                Hraw = scale*Hraw
                Braw = scale*Braw
                h(i,j,ku,kv) = max((hadv(i,j,ku,kv) + ratio*Hraw)/(1.0_dp+ratio), floor_val)
                b(i,j,ku,kv) = max((badv(i,j,ku,kv) + ratio*Braw)/(1.0_dp+ratio), floor_val)
             end do
          end do
       end do
    end do
    !$omp end parallel do
  end subroutine collide_step

  subroutine compute_moments_all(hh, bb)
    real(dp), intent(in) :: hh(nx,ny,nv,nv), bb(nx,ny,nv,nv)
    integer :: i,j,ku,kv
    real(dp) :: mass, mx, my, ener, cx, cy, c2int
    !$omp parallel do collapse(2) private(i,j,ku,kv,mass,mx,my,ener,cx,cy,c2int)
    do j=1,ny
       do i=1,nx
          mass = 0.0_dp; mx = 0.0_dp; my = 0.0_dp; ener = 0.0_dp
          do kv=1,nv
             do ku=1,nv
                mass = mass + hh(i,j,ku,kv)*w(ku,kv)
                mx = mx + cu(ku)*hh(i,j,ku,kv)*w(ku,kv)
                my = my + cv(kv)*hh(i,j,ku,kv)*w(ku,kv)
                ener = ener + 0.5_dp*((cu(ku)**2+cv(kv)**2)*hh(i,j,ku,kv)+bb(i,j,ku,kv))*w(ku,kv)
             end do
          end do
          rho(i,j) = max(mass, 1.0e-14_dp)
          ux(i,j) = mx/(rho(i,j)+eps)
          uy(i,j) = my/(rho(i,j)+eps)
          temp(i,j) = (4.0_dp/3.0_dp)*(ener/(rho(i,j)+eps) - 0.5_dp*(ux(i,j)**2+uy(i,j)**2))
          temp(i,j) = max(temp(i,j), 1.0e-10_dp)
          press(i,j) = 0.5_dp*rho(i,j)*temp(i,j)
          qx(i,j)=0.0_dp; qy(i,j)=0.0_dp
          thetax(i,j)=0.0_dp; thetay(i,j)=0.0_dp; thetaz(i,j)=0.0_dp
          sigxx(i,j)=0.0_dp; sigyy(i,j)=0.0_dp; sigxy(i,j)=0.0_dp
          m3x(i,j)=0.0_dp; m3y(i,j)=0.0_dp; m4x(i,j)=0.0_dp; m4y(i,j)=0.0_dp
          do kv=1,nv
             do ku=1,nv
                cx = cu(ku)-ux(i,j)
                cy = cv(kv)-uy(i,j)
                thetax(i,j) = thetax(i,j) + cx*cx*hh(i,j,ku,kv)*w(ku,kv)
                thetay(i,j) = thetay(i,j) + cy*cy*hh(i,j,ku,kv)*w(ku,kv)
                thetaz(i,j) = thetaz(i,j) + bb(i,j,ku,kv)*w(ku,kv)
                sigxy(i,j) = sigxy(i,j) + cx*cy*hh(i,j,ku,kv)*w(ku,kv)
                c2int = (cx*cx+cy*cy)*hh(i,j,ku,kv) + bb(i,j,ku,kv)
                qx(i,j) = qx(i,j) + 0.5_dp*cx*c2int*w(ku,kv)
                qy(i,j) = qy(i,j) + 0.5_dp*cy*c2int*w(ku,kv)
                m3x(i,j) = m3x(i,j) + cx**3*hh(i,j,ku,kv)*w(ku,kv)
                m3y(i,j) = m3y(i,j) + cy**3*hh(i,j,ku,kv)*w(ku,kv)
                m4x(i,j) = m4x(i,j) + cx**4*hh(i,j,ku,kv)*w(ku,kv)
                m4y(i,j) = m4y(i,j) + cy**4*hh(i,j,ku,kv)*w(ku,kv)
             end do
          end do
          thetax(i,j) = thetax(i,j)/(rho(i,j)+eps)
          thetay(i,j) = thetay(i,j)/(rho(i,j)+eps)
          thetaz(i,j) = thetaz(i,j)/(rho(i,j)+eps)
          sigxx(i,j) = rho(i,j)*thetax(i,j) - press(i,j)
          sigyy(i,j) = rho(i,j)*thetay(i,j) - press(i,j)
          sx(i,j) = m3x(i,j)/(rho(i,j)*max(thetax(i,j),eps)**1.5_dp + eps)
          sy(i,j) = m3y(i,j)/(rho(i,j)*max(thetay(i,j),eps)**1.5_dp + eps)
          kx(i,j) = m4x(i,j)/(rho(i,j)*max(thetax(i,j),eps)**2.0_dp + eps)
          ky(i,j) = m4y(i,j)/(rho(i,j)*max(thetay(i,j),eps)**2.0_dp + eps)
       end do
    end do
    !$omp end parallel do
  end subroutine compute_moments_all

  subroutine residual_and_log(iter, tnow, resmax)
    integer, intent(in) :: iter
    real(dp), intent(in) :: tnow
    real(dp), intent(out) :: resmax
    real(dp) :: rrho, ru, rv, rT
    rrho = maxval(abs(rho-rho_old))/(maxval(abs(rho))+eps)
    ru = maxval(abs(ux-ux_old))/(maxval(abs(ux))+eps)
    rv = maxval(abs(uy-uy_old))/(maxval(abs(uy))+eps)
    rT = maxval(abs(temp-temp_old))/(maxval(abs(temp))+eps)
    resmax = max(max(rrho,ru), max(rv,rT))
    write(*,'(A,I9,A,ES13.5,A,ES13.5,A,4ES13.5)') 'iter=', iter, ' time=', tnow, ' dt=', dt, ' res=', rrho, ru, rv, rT
    write(20,'(I12,6ES18.8)') iter, tnow, dt, rrho, ru, rv, rT
    rho_old = rho; ux_old = ux; uy_old = uy; temp_old = temp
  end subroutine residual_and_log

  subroutine write_block(unit, A)
    integer, intent(in) :: unit
    real(dp), intent(in) :: A(nx,ny)
    integer :: i,j,count
    count = 0
    do j=1,ny
       do i=1,nx
          write(unit,'(ES23.16,2X)', advance='no') A(i,j)
          count = count + 1
          if (mod(count,6) == 0) write(unit,*)
       end do
    end do
    if (mod(count,6) /= 0) write(unit,*)
  end subroutine write_block

  subroutine write_vblock(unit, A)
    integer, intent(in) :: unit
    real(dp), intent(in) :: A(nv,nv)
    integer :: ku,kv,count
    count = 0
    do kv=1,nv
       do ku=1,nv
          write(unit,'(ES23.16,2X)', advance='no') A(ku,kv)
          count = count + 1
          if (mod(count,6) == 0) write(unit,*)
       end do
    end do
    if (mod(count,6) /= 0) write(unit,*)
  end subroutine write_vblock

  subroutine write_all_outputs(prefix)
    character(len=*), intent(in) :: prefix
    integer :: unit, is(6), js(6), k
    character(len=24) :: names(6)
    real(dp) :: speed(nx,ny)
    call compute_moments_all(h,b)
    open(newunit=unit, file=trim(prefix)//'.dat', status='replace', action='write')
    write(unit,*) 'VARIABLES = X, Y, RHO, U, V, T, P, QX, QY'
    write(unit,*) 'ZONE I = ', nx, ', J = ', ny, ', DATAPACKING=BLOCK'
    call write_block(unit,x); call write_block(unit,y); call write_block(unit,rho); call write_block(unit,ux)
    call write_block(unit,uy); call write_block(unit,temp); call write_block(unit,press); call write_block(unit,qx); call write_block(unit,qy)
    close(unit)

    open(newunit=unit, file=trim(prefix)//'_moments.dat', status='replace', action='write')
    write(unit,*) 'VARIABLES = X, Y, RHO, U, V, T, P, QX, QY, THETAX, THETAY, THETAZ, SIGXX, SIGYY, SIGXY, M3X, M3Y, SX, SY, M4X, M4Y, KX, KY'
    write(unit,*) 'ZONE I = ', nx, ', J = ', ny, ', DATAPACKING=BLOCK'
    call write_block(unit,x); call write_block(unit,y); call write_block(unit,rho); call write_block(unit,ux)
    call write_block(unit,uy); call write_block(unit,temp); call write_block(unit,press); call write_block(unit,qx); call write_block(unit,qy)
    call write_block(unit,thetax); call write_block(unit,thetay); call write_block(unit,thetaz)
    call write_block(unit,sigxx); call write_block(unit,sigyy); call write_block(unit,sigxy)
    call write_block(unit,m3x); call write_block(unit,m3y); call write_block(unit,sx); call write_block(unit,sy)
    call write_block(unit,m4x); call write_block(unit,m4y); call write_block(unit,kx); call write_block(unit,ky)
    close(unit)

    speed = sqrt(ux*ux + uy*uy)
    call choose_samples(speed, is, js, names)
    call write_vdf_samples(trim(prefix)//'_vdf_samples.dat', trim(prefix)//'_vdf_samples.txt', is, js, names)
  end subroutine write_all_outputs

  subroutine choose_samples(speed, is, js, names)
    real(dp), intent(in) :: speed(nx,ny)
    integer, intent(out) :: is(6), js(6)
    character(len=24), intent(out) :: names(6)
    names = (/ 'center                  ', 'top_mid                 ', 'bottom_mid              ', 'left_mid                ', 'right_mid               ', 'max_speed               ' /)
    call nearest_cell(0.5_dp, 0.5_dp, is(1), js(1))
    call nearest_cell(0.5_dp, 0.95_dp, is(2), js(2))
    call nearest_cell(0.5_dp, 0.05_dp, is(3), js(3))
    call nearest_cell(0.05_dp, 0.5_dp, is(4), js(4))
    call nearest_cell(0.95_dp, 0.5_dp, is(5), js(5))
    call max_speed_cell(speed, is(6), js(6))
  end subroutine choose_samples

  subroutine nearest_cell(x0,y0,ii,jj)
    real(dp), intent(in) :: x0,y0
    integer, intent(out) :: ii,jj
    integer :: i,j
    real(dp) :: d, dbest
    dbest = huge(1.0_dp); ii=1; jj=1
    do j=1,ny; do i=1,nx
       d = (x(i,j)-x0)**2 + (y(i,j)-y0)**2
       if (d < dbest) then
          dbest=d; ii=i; jj=j
       end if
    end do; end do
  end subroutine nearest_cell

  subroutine max_speed_cell(speed, ii,jj)
    real(dp), intent(in) :: speed(nx,ny)
    integer, intent(out) :: ii,jj
    integer :: i,j
    real(dp) :: best
    best = -1.0_dp; ii=1; jj=1
    do j=1,ny; do i=1,nx
       if (speed(i,j) > best) then
          best = speed(i,j); ii=i; jj=j
       end if
    end do; end do
  end subroutine max_speed_cell

  subroutine write_vdf_samples(datname, txtname, is, js, names)
    character(len=*), intent(in) :: datname, txtname
    integer, intent(in) :: is(6), js(6)
    character(len=24), intent(in) :: names(6)
    integer :: unit, k, ku, kv
    real(dp) :: Ugrid(nv,nv), Vgrid(nv,nv)
    do kv=1,nv; do ku=1,nv
       Ugrid(ku,kv)=cu(ku); Vgrid(ku,kv)=cv(kv)
    end do; end do
    open(newunit=unit, file=datname, status='replace', action='write')
    write(unit,*) 'VARIABLES = U, V, H_center, H_top_mid, H_bottom_mid, H_left_mid, H_right_mid, H_max_speed, B_center, B_top_mid, B_bottom_mid, B_left_mid, B_right_mid, B_max_speed'
    write(unit,*) 'ZONE I = ', nv, ', J = ', nv, ', DATAPACKING=BLOCK'
    call write_vblock(unit,Ugrid); call write_vblock(unit,Vgrid)
    do k=1,6
       call write_vblock(unit,h(is(k),js(k),:,:))
    end do
    do k=1,6
       call write_vblock(unit,b(is(k),js(k),:,:))
    end do
    close(unit)

    open(newunit=unit, file=txtname, status='replace', action='write')
    write(unit,'(A)') 'name i j x y rho u v T'
    do k=1,6
       write(unit,'(A24,2(1X,I6),7(1X,ES23.16))') trim(names(k)), is(k), js(k), x(is(k),js(k)), y(is(k),js(k)), rho(is(k),js(k)), ux(is(k),js(k)), uy(is(k),js(k)), temp(is(k),js(k))
    end do
    close(unit)
  end subroutine write_vdf_samples

  subroutine write_metadata(iter, tnow, conv, res)
    integer, intent(in) :: iter
    real(dp), intent(in) :: tnow, res
    logical, intent(in) :: conv
    integer :: unit
    open(newunit=unit, file=trim(out_prefix)//'_metadata.json', status='replace', action='write')
    write(unit,'(A)') '{'
    write(unit,'(A,I0,A)') '  "nx": ', nx, ','
    write(unit,'(A,I0,A)') '  "ny": ', ny, ','
    write(unit,'(A,I0,A)') '  "nv": ', nv, ','
    write(unit,'(A,ES23.16,A)') '  "Kn": ', kn, ','
    write(unit,'(A,ES23.16,A)') '  "lid_u": ', lid_u, ','
    write(unit,'(A,ES23.16,A)') '  "wall_T": ', wall_T, ','
    write(unit,'(A,ES23.16,A)') '  "dt": ', dt, ','
    write(unit,'(A,I0,A)') '  "iteration": ', iter, ','
    write(unit,'(A,ES23.16,A)') '  "time": ', tnow, ','
    write(unit,'(A,ES23.16,A)') '  "final_residual": ', res, ','
    write(unit,'(A,A,A)') '  "model": "', trim(model), '",'
    if (conv) then
       write(unit,'(A)') '  "converged": true'
    else
       write(unit,'(A)') '  "converged": false'
    end if
    write(unit,'(A)') '}'
    close(unit)
  end subroutine write_metadata

  function int_to_str(i) result(s)
    integer, intent(in) :: i
    character(len=32) :: s
    write(s,'(I0)') i
  end function int_to_str

end program dvm2d_cavity_shakhov
