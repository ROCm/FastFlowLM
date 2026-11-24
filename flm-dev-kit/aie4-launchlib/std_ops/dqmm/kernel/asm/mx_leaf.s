	.text
	.section	.text.mx_leaf,"ax",@progbits
	.globl	mx_leaf
	.p2align	5
	.type	mx_leaf,@function
mx_leaf:
	mov	p3, p0
	nop
	mov	p0, p2
	nop
	mov	p2, p3
	nop
	mov	r26, r8
	mov	r27, r9
	mov	r20, r0
	movx	r8, #776
	movx	r9, #776
	movx	r24, #0
	movx	r25, #0
	movxm	m5, #-8448
	add	r8, r8, r1
	jnz	r1, #.Lnoload
	nop
	nop
	nop
	nop
	nop
	vlda	cmah0, [p3, #0x80]
	vlda	cmal0, [p3], #0x100
	vlda	cmah1, [p3, #0x80]
	vlda	cmal1, [p3], #0x100
	vlda	cmah2, [p3, #0x80]
	vlda	cmal2, [p3], #0x100
	vlda	cmah3, [p3, #0x80]
	vlda	cmal3, [p3], #0x100
	vlda	cmah4, [p3, #0x80]
	vlda	cmal4, [p3], #0x100
	vlda	cmah5, [p3, #0x80]
	vlda	cmal5, [p3], #0x100
	vlda	cmah6, [p3, #0x80]
	vlda	cmal6, [p3], #0x100
	vlda	cmah7, [p3, #0x80]
	vlda	cmal7, [p3], #0x100
	vlda	cmah8, [p3, #0x80]
	vlda	cmal8, [p3], #0x100
	vlda	cmah9, [p3, #0x80]
	vlda	cmal9, [p3], #0x100
	vlda	cmah10, [p3, #0x80]
	vlda	cmal10, [p3], #0x100
	vlda	cmah11, [p3, #0x80]
	vlda	cmal11, [p3], #0x100
	vlda	cmah12, [p3, #0x80]
	vlda	cmal12, [p3], #0x100
	vlda	cmah13, [p3, #0x80]
	vlda	cmal13, [p3], #0x100
	vlda	cmah14, [p3, #0x80]
	vlda	cmal14, [p3], #0x100
	vlda	cmah15, [p3, #0x80]
	vlda	cmal15, [p3], #0x100
	vlda	cmah16, [p3, #0x80]
	vlda	cmal16, [p3], #0x100
	vlda	cmah17, [p3, #0x80]
	vlda	cmal17, [p3], #0x100
	vlda	cmah18, [p3, #0x80]
	vlda	cmal18, [p3], #0x100
	vlda	cmah19, [p3, #0x80]
	vlda	cmal19, [p3], #0x100
	vlda	cmah20, [p3, #0x80]
	vlda	cmal20, [p3], #0x100
	vlda	cmah21, [p3, #0x80]
	vlda	cmal21, [p3], #0x100
	vlda	cmah22, [p3, #0x80]
	vlda	cmal22, [p3], #0x100
	vlda	cmah23, [p3, #0x80]
	vlda	cmal23, [p3], #0x100
	vlda	cmah24, [p3, #0x80]
	vlda	cmal24, [p3], #0x100
	vlda	cmah25, [p3, #0x80]
	vlda	cmal25, [p3], #0x100
	vlda	cmah26, [p3, #0x80]
	vlda	cmal26, [p3], #0x100
	vlda	cmah27, [p3, #0x80]
	vlda	cmal27, [p3], #0x100
	vlda	cmah28, [p3, #0x80]
	vlda	cmal28, [p3], #0x100
	vlda	cmah29, [p3, #0x80]
	vlda	cmal29, [p3], #0x100
	vlda	cmah30, [p3, #0x80]
	vlda	cmal30, [p3], #0x100
	vlda	cmah31, [p3, #0x80]
	vlda	cmal31, [p3], #0x100
	vlda	cmbh0, [p3, #0x80]
	vlda	cmbl0, [p3], #0x100
	vlda	cmbh1, [p3, #0x80]
	vlda	cmbl1, [p3], #0x100
	vlda	cmbh2, [p3, #0x80]
	vlda	cmbl2, [p3], #0x100
	vlda	cmbh3, [p3, #0x80]
	vlda	cmbl3, [p3], #0x100
	vlda	cmbh4, [p3, #0x80]
	vlda	cmbl4, [p3], #0x100
	vlda	cmbh5, [p3, #0x80]
	vlda	cmbl5, [p3], #0x100
	vlda	cmbh6, [p3, #0x80]
	vlda	cmbl6, [p3], #0x100
	vlda	cmbh7, [p3, #0x80]
	vlda	cmbl7, [p3], #0x100
	vlda	cmbh8, [p3, #0x80]
	vlda	cmbl8, [p3], #0x100
	vlda	cmbh9, [p3, #0x80]
	vlda	cmbl9, [p3], #0x100
	vlda	cmbh10, [p3, #0x80]
	vlda	cmbl10, [p3], #0x100
	vlda	cmbh11, [p3, #0x80]
	vlda	cmbl11, [p3], #0x100
	vlda	cmbh12, [p3, #0x80]
	vlda	cmbl12, [p3], #0x100
	vlda	cmbh13, [p3, #0x80]
	vlda	cmbl13, [p3], #0x100
	vlda	cmbh14, [p3, #0x80]
	vlda	cmbl14, [p3], #0x100
	vlda	cmbh15, [p3, #0x80]
	vlda	cmbl15, [p3], #0x100
	vlda	cmbh16, [p3, #0x80]
	vlda	cmbl16, [p3], #0x100
	vlda	cmbh17, [p3, #0x80]
	vlda	cmbl17, [p3], #0x100
	vlda	cmbh18, [p3, #0x80]
	vlda	cmbl18, [p3], #0x100
	vlda	cmbh19, [p3, #0x80]
	vlda	cmbl19, [p3], #0x100
	vlda	cmbh20, [p3, #0x80]
	vlda	cmbl20, [p3], #0x100
	vlda	cmbh21, [p3, #0x80]
	vlda	cmbl21, [p3], #0x100
	vlda	cmbh22, [p3, #0x80]
	vlda	cmbl22, [p3], #0x100
	vlda	cmbh23, [p3, #0x80]
	vlda	cmbl23, [p3], #0x100
	vlda	cmbh24, [p3, #0x80]
	vlda	cmbl24, [p3], #0x100
	vlda	cmbh25, [p3, #0x80]
	vlda	cmbl25, [p3], #0x100
	vlda	cmbh26, [p3, #0x80]
	vlda	cmbl26, [p3], #0x100
	vlda	cmbh27, [p3, #0x80]
	vlda	cmbl27, [p3], #0x100
	vlda	cmbh28, [p3, #0x80]
	vlda	cmbl28, [p3], #0x100
	vlda	cmbh29, [p3, #0x80]
	vlda	cmbl29, [p3], #0x100
	vlda	cmbh30, [p3, #0x80]
	vlda	cmbl30, [p3], #0x100
	vlda	cmbh31, [p3, #0x80]
	vlda	cmbl31, [p3], #0x100
.Lnoload:
	vldb.fill	[p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #10
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25
	vldb.fill	[p0, lf0, r24] ; movs	i2, #26
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24]
	vldb.fill	[p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	mova	r25, #0
	nop
	vlda.fill	[p1, lf1, r25]
	vlda.pop	mxi_y0, [p1, lf1, r25]
	vlda.pop	mxi_y1, [p1, lf1, r25]
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
.Lbody:
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x2, mxi_zb, r8
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x0, mxi_zb, r8
	padda	[p1], m5 ; mmac.f	dmb27, dmb27, mxi_x2, mxi_zb, r8
	mmac.f	dmb28, dmb28, mxi_x0, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x2, mxi_zb, r8
	movs	i1, #1 ; movx	r8, #776
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x1, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x3, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x1, mxi_zb, r9
	mmac.f	dmb27, dmb27, mxi_x3, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb28, dmb28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x1, mxi_zb, r9
	movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x3, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x2, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x0, mxi_zb, r9
	padda	[p1], m5 ; mmac.f	dmb27, dmb27, mxi_x2, mxi_zb, r9
	mmac.f	dmb28, dmb28, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x2, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x1, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x3, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x1, mxi_zb, r9
	mmac.f	dmb27, dmb27, mxi_x3, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb28, dmb28, mxi_x1, mxi_zb, r9 ; add	r20, r20, #-1
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i3, #3 ; mmac.f	dmb30, dmb30, mxi_x1, mxi_zb, r9
	movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x3, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; jnz	r20, #.Lbody
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	vst	cmah0, [p2, #0x80]
	vst	cmal0, [p2], #0x100
	vst	cmah1, [p2, #0x80]
	vst	cmal1, [p2], #0x100
	vst	cmah2, [p2, #0x80]
	vst	cmal2, [p2], #0x100
	vst	cmah3, [p2, #0x80]
	vst	cmal3, [p2], #0x100
	vst	cmah4, [p2, #0x80]
	vst	cmal4, [p2], #0x100
	vst	cmah5, [p2, #0x80]
	vst	cmal5, [p2], #0x100
	vst	cmah6, [p2, #0x80]
	vst	cmal6, [p2], #0x100
	vst	cmah7, [p2, #0x80]
	vst	cmal7, [p2], #0x100
	vst	cmah8, [p2, #0x80]
	vst	cmal8, [p2], #0x100
	vst	cmah9, [p2, #0x80]
	vst	cmal9, [p2], #0x100
	vst	cmah10, [p2, #0x80]
	vst	cmal10, [p2], #0x100
	vst	cmah11, [p2, #0x80]
	vst	cmal11, [p2], #0x100
	vst	cmah12, [p2, #0x80]
	vst	cmal12, [p2], #0x100
	vst	cmah13, [p2, #0x80]
	vst	cmal13, [p2], #0x100
	vst	cmah14, [p2, #0x80]
	vst	cmal14, [p2], #0x100
	vst	cmah15, [p2, #0x80]
	vst	cmal15, [p2], #0x100
	vst	cmah16, [p2, #0x80]
	vst	cmal16, [p2], #0x100
	vst	cmah17, [p2, #0x80]
	vst	cmal17, [p2], #0x100
	vst	cmah18, [p2, #0x80]
	vst	cmal18, [p2], #0x100
	vst	cmah19, [p2, #0x80]
	vst	cmal19, [p2], #0x100
	vst	cmah20, [p2, #0x80]
	vst	cmal20, [p2], #0x100
	vst	cmah21, [p2, #0x80]
	vst	cmal21, [p2], #0x100
	vst	cmah22, [p2, #0x80]
	vst	cmal22, [p2], #0x100
	vst	cmah23, [p2, #0x80]
	vst	cmal23, [p2], #0x100
	vst	cmah24, [p2, #0x80]
	vst	cmal24, [p2], #0x100
	vst	cmah25, [p2, #0x80]
	vst	cmal25, [p2], #0x100
	vst	cmah26, [p2, #0x80]
	vst	cmal26, [p2], #0x100
	vst	cmah27, [p2, #0x80]
	vst	cmal27, [p2], #0x100
	vst	cmah28, [p2, #0x80]
	vst	cmal28, [p2], #0x100
	vst	cmah29, [p2, #0x80]
	vst	cmal29, [p2], #0x100
	vst	cmah30, [p2, #0x80]
	vst	cmal30, [p2], #0x100
	vst	cmah31, [p2, #0x80]
	vst	cmal31, [p2], #0x100
	vst	cmbh0, [p2, #0x80]
	vst	cmbl0, [p2], #0x100
	vst	cmbh1, [p2, #0x80]
	vst	cmbl1, [p2], #0x100
	vst	cmbh2, [p2, #0x80]
	vst	cmbl2, [p2], #0x100
	vst	cmbh3, [p2, #0x80]
	vst	cmbl3, [p2], #0x100
	vst	cmbh4, [p2, #0x80]
	vst	cmbl4, [p2], #0x100
	vst	cmbh5, [p2, #0x80]
	vst	cmbl5, [p2], #0x100
	vst	cmbh6, [p2, #0x80]
	vst	cmbl6, [p2], #0x100
	vst	cmbh7, [p2, #0x80]
	vst	cmbl7, [p2], #0x100
	vst	cmbh8, [p2, #0x80]
	vst	cmbl8, [p2], #0x100
	vst	cmbh9, [p2, #0x80]
	vst	cmbl9, [p2], #0x100
	vst	cmbh10, [p2, #0x80]
	vst	cmbl10, [p2], #0x100
	vst	cmbh11, [p2, #0x80]
	vst	cmbl11, [p2], #0x100
	vst	cmbh12, [p2, #0x80]
	vst	cmbl12, [p2], #0x100
	vst	cmbh13, [p2, #0x80]
	vst	cmbl13, [p2], #0x100
	vst	cmbh14, [p2, #0x80]
	vst	cmbl14, [p2], #0x100
	vst	cmbh15, [p2, #0x80]
	vst	cmbl15, [p2], #0x100
	vst	cmbh16, [p2, #0x80]
	vst	cmbl16, [p2], #0x100
	vst	cmbh17, [p2, #0x80]
	vst	cmbl17, [p2], #0x100
	vst	cmbh18, [p2, #0x80]
	vst	cmbl18, [p2], #0x100
	vst	cmbh19, [p2, #0x80]
	vst	cmbl19, [p2], #0x100
	vst	cmbh20, [p2, #0x80]
	vst	cmbl20, [p2], #0x100
	vst	cmbh21, [p2, #0x80]
	vst	cmbl21, [p2], #0x100
	vst	cmbh22, [p2, #0x80]
	vst	cmbl22, [p2], #0x100
	vst	cmbh23, [p2, #0x80]
	vst	cmbl23, [p2], #0x100
	vst	cmbh24, [p2, #0x80]
	vst	cmbl24, [p2], #0x100
	vst	cmbh25, [p2, #0x80]
	vst	cmbl25, [p2], #0x100
	vst	cmbh26, [p2, #0x80]
	vst	cmbl26, [p2], #0x100
	vst	cmbh27, [p2, #0x80]
	vst	cmbl27, [p2], #0x100
	vst	cmbh28, [p2, #0x80]
	vst	cmbl28, [p2], #0x100
	vst	cmbh29, [p2, #0x80]
	vst	cmbl29, [p2], #0x100
	vst	cmbh30, [p2, #0x80]
	vst	cmbl30, [p2], #0x100
	vst	cmbh31, [p2, #0x80]
	vst	cmbl31, [p2], #0x100
	ret	lr
	nop
	nop
	nop
	mov	r8, r26
	mov	r9, r27
.Lmx_leaf_end:
	.size	mx_leaf, .Lmx_leaf_end-mx_leaf
