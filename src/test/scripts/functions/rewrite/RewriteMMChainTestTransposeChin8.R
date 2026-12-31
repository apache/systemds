#-------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
# 
#   http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
#-------------------------------------------------------------

args <- commandArgs(TRUE)
options(digits=22)
library("Matrix")

n=30
m=1
o=7
p=5
q=10
r=20

A = matrix(1:(n*m), n, m, byrow=TRUE)
B = matrix(2.0, m, o)
C = matrix(3.0, o, p)
D = matrix(2.0, p, q)
E = matrix(3.0, r, q)

R = A %*% t(E %*% (t(D) %*% t(B %*% C)))

writeMM(as(R, "CsparseMatrix"), paste(args[2], "R", sep=""));
